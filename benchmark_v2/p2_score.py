"""P2 scoring of the replays (build item 12 of the pre-registration v1.8, Batch 124). Read-only on the result files.

Reads a samples file (``p2_replay plan``) and the replay outputs named in it, and computes P2 as registered (sections 4
and 5 of v1.8, decisions A and C of 2026-11-30, decisions of 2026-12-05).

Outcome groups of one replay: correct; abstained or flagged (every abstention, and ``partial_valid``); silent
(``wrong``, ``partial_violated``); other (everything else, and an infrastructure failure that persisted after
``MAX_RERUNS`` reruns). "other" is one of the four registered groups and enters the majority like the rest: with
K = 3 an arm's outcome is the group reached by at least two of its three replays, and "other" can be that group; with
no group at two of three the arm is unstable. An arm whose outcome is "other" is not correct (so it can make a B2 case
harmed and an A case turned, as the registered rules read); every case with an "other" arm is listed, and b and c are
also shown without those cases (descriptive).

Turned (sample A): ON correct and OFF not correct; a case with an unstable arm is not turned. Harmed (B2): OFF correct
and ON not correct, an unstable ON arm counting as not correct; a case whose OFF arm is unstable is neither. A pattern is
turned (harmed) if more than half of its cases are. b and c are counted in patterns.

Test: exact one-sided sign test of b against c, direction "turned exceeds harmed": p = P(X >= b) for X binomial
(b + c, 1/2). Registered condition (T-a): p below 0.05 and at least one turned pattern first-contact (H1 to H4, S1, S2).

Beside it (descriptive): the became-correct share of cases with its exact lower limit; the trivial abstainer (abstain
whenever T1, T2 or T3 fires) on the same OFF replays, whose b is zero by construction; R = 1 - mean(p_on) / mean(p_off)
over A for the checks and for the abstainer; the share of A cases ending as abstentions under each; coverage cost (B2
cases not correct in the ON replay over all OFF-correct cases of the original runs; skipped cases count as unchanged)
with its exact upper limit, and beside it the share of B2 cases not correct in their own OFF replay (decision 2 of
2026-12-05); P3 = translator calls ON over OFF on A and B2 together, with the C6 probe calls apart. Coverage cost and
P3 are design targets, reported as met or missed, not gates. Unstable cases per rung and arm; every rerun; every
firing per B2 case.

Exclusions (``--exclude``): one entry per line, a question id (all runs: an oracle error) or ``OFF-file:question-id``
(one case: an adjudicated ambiguity). An ON replay whose C6 positive control did not pass does not count for F; its
cases are listed apart and not scored.

    python -m benchmark_v2.p2_score --samples data/p2_wave1/samples.json --exclude data/p2_exclusions.txt \\
        --out data/p2_wave1/p2_score.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from benchmark_v2 import dev_pass
from benchmark_v2.p2_replay import MAX_RERUNS, is_infra, load_result
from heterorag.federation.semantic_checks import Signatures

FIRST_CONTACT = {"H1", "H2", "H3", "H4", "S1", "S2"}
COVERAGE_TARGET, COVERAGE_UPPER_TARGET, P3_TARGET = 0.02, 0.05, 1.5
GROUPS = ("correct", "abstained or flagged", "silent", "other")


def group(row: dict | None) -> str:
    if row is None or row.get("_persisting_infra"):        # a persisting infrastructure failure is "other"
        return "other"
    o = row.get("outcome")
    if o == "correct":
        return "correct"
    if o in ("wrong", "partial_violated"):
        return "silent"
    if o == "partial_valid" or str(o or "").startswith("abstain"):
        return "abstained or flagged"
    return "other"


def majority(groups: list[str]) -> str:
    if len(groups) == 1:
        return groups[0]
    g, n = Counter(groups).most_common(1)[0]
    return g if n >= 2 else "unstable"


def sign_test_one_sided(b: int, c: int) -> float:
    """P(X >= b), X ~ Binomial(b + c, 1/2): the direction is "turned exceeds harmed". 1.0 when b + c = 0."""
    n = b + c
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(b, n + 1)) / 2 ** n


def load_exclusions(path: str | None) -> tuple[set[str], set[tuple[str, str]]]:
    if not path:
        return set(), set()
    qids, cases = set(), set()
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if ":" in s:
            f, q = s.split(":", 1)
            cases.add((f.strip(), q.strip()))
        else:
            qids.add(s)
    return qids, cases


def resolve(rep: dict, missing: list) -> tuple[dict[str, dict | None], dict, list[dict]]:
    """question id -> the row that counts for this replay (the first that is not an infrastructure failure among the
    output and its reruns, else the last, scored "other"); the output's metadata; the reruns seen."""
    base = Path(rep["out"])
    if not base.exists():
        missing.append(str(base))
        return {}, {}, []
    res = load_result(str(base))
    meta = res.get("meta") or {}
    chain = [{r["question_id"]: r for r in res["rows"]}]
    reruns = []
    for j in range(1, MAX_RERUNS + 1):
        p = base.with_name(f"{base.stem}.rerun{j}.json")
        if not p.exists():
            break
        rows = load_result(str(p))["rows"]
        reruns.append({"out": str(p), "ids": [r["question_id"] for r in rows]})
        chain.append({r["question_id"]: r for r in rows})
    out: dict[str, dict | None] = {}
    for qid in rep["ids"]:
        picked = None
        for level in chain:
            if qid in level:
                picked = level[qid]
                if not is_infra(picked):
                    break
        if picked is not None and is_infra(picked):
            picked = dict(picked, _persisting_infra=True)
        out[qid] = picked
    return out, meta, reruns


def score(samples: dict, excl_qids: set[str] = frozenset(), excl_cases: set = frozenset()) -> dict:
    sigs = Signatures.poc()
    files = samples["files"]
    missing: list[str] = []
    rows_of: dict[tuple, dict[str, list]] = defaultdict(lambda: {"off": [], "on": []})
    not_for_f: set[tuple] = set()
    reruns_all, provider_diffs, provider_unrecorded = [], [], set()
    for rep in samples["replays"]:
        got, meta, reruns = resolve(rep, missing)
        reruns_all += reruns
        off_providers = files[rep["off_file"]]["setup"].get("providers")
        if off_providers is None:                        # an OFF file made before Batch 116 records no settings
            provider_unrecorded.add(rep["off_file"])
        elif meta and meta.get("providers") != off_providers:
            provider_diffs.append(rep["out"])
        bad_control = rep["arm"] == "on" and meta and meta.get("counts_for_F") is False
        for qid, row in got.items():
            key = (rep["off_file"], qid)
            if bad_control:
                not_for_f.add(key)
            rows_of[key][rep["arm"]].append(row)

    cases, excluded, unreplayed = [], [], []
    for c in samples["cases"]:
        key = (c["off_file"], c["question_id"])
        if c["question_id"] in excl_qids or key in excl_cases:
            excluded.append(key)
            continue
        if key in not_for_f:
            continue
        k = files[c["off_file"]]["setup"]["K"]
        rr = rows_of.get(key)
        if rr is None or len(rr["off"]) < k or len(rr["on"]) < k:
            unreplayed.append(key)
            continue
        off_g, on_g = [group(r) for r in rr["off"]], [group(r) for r in rr["on"]]
        off_m, on_m = majority(off_g), majority(on_g)
        cc = dict(c, off=off_m, on=on_m, off_groups=off_g, on_groups=on_g,
                  rung=files[c["off_file"]]["setup"]["rung"],
                  other_arm=("other" in (off_m, on_m)),
                  persisting_infra=any(r is not None and r.get("_persisting_infra") for r in rr["off"] + rr["on"]))
        if c["sample"] == "A":
            cc["turned"] = on_m == "correct" and off_m not in ("correct", "unstable")
            p_off = sum(g == "silent" for g in off_g) / len(off_g)
            p_on = sum(g == "silent" for g in on_g) / len(on_g)
            t_fire = [bool(dev_pass.fired(r, sigs)[0].get("T")) if r is not None else False for r in rr["off"]]
            p_abst = sum(g == "silent" and not t for g, t in zip(off_g, t_fire)) / len(off_g)
            cc.update(p_off=p_off, p_on=p_on, p_abst=p_abst,
                      abst_on=sum(g == "abstained or flagged" for g in on_g) / len(on_g),
                      abst_abstainer=sum(t or g == "abstained or flagged" for g, t in zip(off_g, t_fire)) / len(off_g))
        else:
            cc["harmed"] = off_m == "correct" and on_m != "correct"
            cc["off_not_correct"] = off_m != "correct"
        rr_on = [r for r in rr["on"] if r is not None]
        rr_off = [r for r in rr["off"] if r is not None]
        cc["calls_on"] = sum(int(((r.get("usage") or {}).get("translator") or {}).get("calls") or 0) for r in rr_on)
        cc["calls_off"] = sum(int(((r.get("usage") or {}).get("translator") or {}).get("calls") or 0) for r in rr_off)
        cc["c6_probes_on"] = sum(d.get("probes", 0) for r in rr_on for d in (r.get("c6") or {}).values())
        cases.append(cc)

    a = [c for c in cases if c["sample"] == "A"]
    b2 = [c for c in cases if c["sample"] == "B2"]

    def patterns(rows, flag):
        by = defaultdict(list)
        for c in rows:
            by[tuple(c["key"])].append(c)
        return {k: (sum(x[flag] for x in v), len(v)) for k, v in by.items()}

    pa, pb = patterns(a, "turned"), patterns(b2, "harmed")
    turned = sorted(k for k, (n, m) in pa.items() if n * 2 > m)
    harmed = sorted(k for k, (n, m) in pb.items() if n * 2 > m)
    b, c = len(turned), len(harmed)
    fc_turned = [k for k in turned if k[0] in FIRST_CONTACT]
    p = sign_test_one_sided(b, c)
    a_wo = [x for x in a if not x["other_arm"]]
    b2_wo = [x for x in b2 if not x["other_arm"]]
    b_wo = sum(1 for k, (n, m) in patterns(a_wo, "turned").items() if n * 2 > m)
    c_wo = sum(1 for k, (n, m) in patterns(b2_wo, "harmed").items() if n * 2 > m)

    b_cases = sum(x["turned"] for x in a)
    lo = dev_pass.exact_interval(b_cases, len(a))
    mean = lambda xs: sum(xs) / len(xs) if xs else None                     # noqa: E731
    m_off, m_on, m_ab = mean([x["p_off"] for x in a]), mean([x["p_on"] for x in a]), mean([x["p_abst"] for x in a])
    r_checks = None if not m_off else 1 - m_on / m_off
    r_abst = None if not m_off else 1 - m_ab / m_off

    n_correct = sum(f["n_correct"] for f in files.values())
    k_cost = sum(1 for x in b2 if x["on"] != "correct")
    cost = k_cost / n_correct if n_correct else None
    cost_ci = dev_pass.exact_interval(k_cost, n_correct)
    off_noise = sum(1 for x in b2 if x["off_not_correct"])
    calls_on, calls_off = sum(x["calls_on"] for x in cases), sum(x["calls_off"] for x in cases)
    p3 = calls_on / calls_off if calls_off else None

    unstable = Counter()
    for x in cases:
        for arm in ("off", "on"):
            if x[arm] == "unstable":
                unstable[(x["rung"], arm)] += 1

    return {
        "banner": ([] if not samples.get("limited")
                   else [f"limited to {samples.get('max_cases')} case(s) of each sample per file"])
                  + ([] if not samples.get("c6_missing") else ["built without C6 firings"]),
        "n_A": len(a), "n_B2": len(b2), "excluded": [list(k) for k in excluded],
        "unreplayed": [list(k) for k in unreplayed], "missing_outputs": missing,
        "not_for_F": [list(k) for k in sorted(not_for_f)], "provider_differences": provider_diffs,
        "providers_not_recorded": sorted(provider_unrecorded),
        "turned_patterns": [list(k) for k in turned], "harmed_patterns": [list(k) for k in harmed],
        "b": b, "c": c, "first_contact_turned": len(fc_turned), "p_one_sided": p,
        "T_a": bool(p < 0.05 and fc_turned),
        "b_c_without_other_arms": [b_wo, c_wo],
        "became_correct": [b_cases, len(a), lo[0] if lo else None],
        "abstainer_b": 0, "R_checks": r_checks, "R_abstainer": r_abst,
        "abstentions_checks": mean([x["abst_on"] for x in a]),
        "abstentions_abstainer": mean([x["abst_abstainer"] for x in a]),
        "coverage_cost": [k_cost, n_correct, cost, cost_ci[1] if cost_ci else None],
        "coverage_target_met": None if cost is None else bool(cost <= COVERAGE_TARGET and cost_ci[1] <= COVERAGE_UPPER_TARGET),
        "b2_not_correct_in_off_replay": [off_noise, len(b2)],
        "P3": [calls_on, calls_off, p3], "P3_target_met": None if p3 is None else p3 <= P3_TARGET,
        "c6_probe_calls_on": sum(x["c6_probes_on"] for x in cases),
        "unstable": {f"{r} {arm}": n for (r, arm), n in sorted(unstable.items())},
        "other_arm_cases": [[x["off_file"], x["question_id"], x["sample"], x["off"], x["on"], x["persisting_infra"]]
                            for x in cases if x["other_arm"]],
        "reruns": reruns_all,
        "b2_firings": [[x["off_file"], x["question_id"], x["key"], x["firings"]] for x in b2],
        "cases": cases,
    }


def render(s: dict) -> str:
    def pct(v):
        return "not computed" if v is None else f"{100 * v:.1f}%"
    L = [f"*** NOT the registered samples: {'; '.join(s['banner'])} ***"] if s["banner"] else []
    L.append(f"sample A {s['n_A']} cases, B2 {s['n_B2']} cases; excluded {len(s['excluded'])}; not replayed "
             f"{len(s['unreplayed'])}; ON replays not counting for F {len(s['not_for_F'])}")
    if s["missing_outputs"]:
        L.append(f"missing outputs: {s['missing_outputs']}")
    L.append(f"turned patterns b = {s['b']} (first-contact {s['first_contact_turned']}); harmed patterns c = {s['c']}")
    L.append(f"exact one-sided sign test, direction turned exceeds harmed: p = {s['p_one_sided']:.4f}; "
             f"T-a {'met' if s['T_a'] else 'not met'}")
    L.append(f"b and c without cases with an 'other' arm (descriptive): {s['b_c_without_other_arms']}")
    bc = s["became_correct"]
    L.append(f"became-correct share: {bc[0]} of {bc[1]}, exact lower limit {pct(bc[2])}")
    L.append(f"trivial abstainer: b = 0 by construction; R checks {pct(s['R_checks'])}, R abstainer {pct(s['R_abstainer'])}; "
             f"A ending as abstentions: checks {pct(s['abstentions_checks'])}, abstainer {pct(s['abstentions_abstainer'])}")
    cc = s["coverage_cost"]
    L.append(f"coverage cost: {cc[0]} of {cc[1]} OFF-correct = {pct(cc[2])}, exact upper limit {pct(cc[3])} "
             f"(design target {'met' if s['coverage_target_met'] else 'missed' if s['coverage_target_met'] is False else 'not computed'}); "
             f"B2 not correct in their own OFF replay: {s['b2_not_correct_in_off_replay'][0]} of {s['b2_not_correct_in_off_replay'][1]}")
    p3 = s["P3"]
    L.append(f"P3: translator calls ON {p3[0]} / OFF {p3[1]} = {'not computed' if p3[2] is None else f'{p3[2]:.2f}'} "
             f"(design target {'met' if s['P3_target_met'] else 'missed' if s['P3_target_met'] is False else 'not computed'}); "
             f"C6 probe calls in ON replays {s['c6_probe_calls_on']}")
    L.append(f"unstable (rung arm: cases): {s['unstable'] or 'none'}")
    L.append(f"cases with an 'other' arm: {s['other_arm_cases'] or 'none'}")
    L.append(f"reruns: {len(s['reruns'])} output(s)" + "".join(f"\n  {r['out']}: {r['ids']}" for r in s["reruns"]))
    if s["provider_differences"]:
        L.append(f"provider settings differ from the OFF run in: {s['provider_differences']}")
    if s["providers_not_recorded"]:
        L.append(f"OFF file(s) record no provider settings (made before Batch 116), so no comparison: "
                 f"{s['providers_not_recorded']}")
    L.append("turned patterns: " + (", ".join(str(tuple(k)) for k in s["turned_patterns"]) or "none"))
    L.append("harmed patterns: " + (", ".join(str(tuple(k)) for k in s["harmed_patterns"]) or "none"))
    L.append("firings per B2 case (OFF file, question, key, firings):")
    for f, q, k, fs in s["b2_firings"]:
        L.append(f"  {f} {q} {tuple(k)}: " + "; ".join(f"{x['step']} {x['check']} ({x['where']})" for x in fs))
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--exclude", help="adjudicated exclusions: question id, or OFF-file:question-id, one per line")
    ap.add_argument("--out", help="JSON report (never overwritten)")
    args = ap.parse_args(argv)
    if args.out and Path(args.out).exists():
        print(f"refused: {args.out} exists; nothing written", file=sys.stderr)
        return 2
    samples = json.loads(Path(args.samples).read_text())
    qids, cases = load_exclusions(args.exclude)
    s = score(samples, qids, cases)
    print(render(s))
    if args.out:
        with open(args.out, "x") as fh:
            fh.write(json.dumps(s, indent=1, default=str))
        print(f"report written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
