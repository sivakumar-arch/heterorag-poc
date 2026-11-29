"""
benchmark_v2/agent_compare.py
=============================
The agent comparison of the pre-registration (section 5; build item 6, Batch 115): the pipeline on Haiku 5.5 (run 1 of
the registered runs) against the Python-tool agent on Haiku 5.5, on the same questions. Descriptive: outside H, L,
T-a to T-c and every decision rule.

    python -m benchmark_v2.agent_compare --pipeline data/w1a_h55_run1.json --agent data/w1a_agent_h55.json \\
        --questions data/questions_w1a.jsonl --out data/agent_compare_w1a.json

What it refuses before it computes anything: a file that is not complete or holds rows lost to an unreachable API; two
files that do not cover the same questions, or a question missing from the questions file; a model other than
``--model`` in either file (the pipeline's planner and translator, the agent's model); an agent file whose recorded
protocol differs from the registered one (arm python, cap 10,000, 10 turns, 50 rows and 5,000 characters shown, the
reply text not read as an answer, reply limit 4,096, Python timeout 30 s, the prompt and tool hashes of the cp1b runs).
A file made before Batch 114 records part of that protocol only; it is accepted with ``--allow-unrecorded-protocol``,
which lists what it does not record (the dev check).

Scoring (decision of 2026-11-29). Both systems are scored by ``run_slice.classify`` (set semantics): the pipeline's
``outcome``, the agent's ``outcome_classify`` (Batch 114). For an agent file made before Batch 114 the answer is read
back from the transcript's final_answer call and classified; where that call was cut in the file, the agent's own
outcome is used and the row is counted as not recovered. The agent scorer's own outcome is reported beside, with the
rows on which the two put the answer in different groups. Groups: correct; silent (an answer given as exact that is
wrong: wrong, partial_violated); flagged (the pipeline's honest partial label: partial_valid); abstained (an
abstention or no answer). Silent is reported after the ambiguity rule (``ambiguity.match``: an answer that equals a
stored alternative reading), with the raw count beside. An agent's H1 answer is a number and carries no counted set,
so the ambiguity rule cannot apply to it.

Rates per shape, per stratum and pooled, each with the exact (Clopper-Pearson) 95% interval. Cost per question in
tokens (the primary measure) and in USD at list prices (secondary, with their date).

Paired difference, pipeline minus agent, pooled over the questions, for the correct rate and the silent rate (method
fixed 2026-11-29): b = questions where only the pipeline has the outcome, c = only the agent. Below 20 discordant
questions: b and c, the exact two-sided sign test and the exact Clopper-Pearson interval on b/(b+c). At 20 or more: the
percentile bootstrap of the difference in rates, resampling questions with replacement, 10,000 resamples, seeded with
the case-sheet seed (``floor_compare.SEED``); the limits are the 2.5th and 97.5th percentiles by nearest rank.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from benchmark_v2 import agent_baseline as ab
from benchmark_v2.ambiguity import match
from benchmark_v2.cp1_report import tokens
from benchmark_v2.dev_pass import exact_interval, sign_test, strata_of
from benchmark_v2.floor_compare import SEED
from benchmark_v2.repeat_summary import group

MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT, PRICE_DATE = 0.10, 0.50, "2026-10-18"     # Haiku 5.5, USD per million tokens, prompts <= 100,000
RESAMPLES, BOOTSTRAP_FROM = 10_000, 20
REGISTERED = {"arm": "python", "cap": ab.CAP, "max_turns": ab.DEFAULT_MAX_TURNS, "show_rows": ab.SHOW_ROWS,
              "show_chars": ab.SHOW_CHARS, "accept_text_final": False, "max_tokens": ab.DEFAULT_MAX_TOKENS,
              "python_seconds": ab.PYTHON_SECONDS, **ab.CP1B_PYTHON_ARM}
EXIT_INPUT = 2
GROUPS = ("correct", "silent", "flagged", "abstained")


class InputError(ValueError):
    pass


# ----------------------------------------------------------------------------- loading and the refusals

def load_run(path: str) -> tuple[dict, list[dict]]:
    data = json.loads(Path(path).read_text())
    meta, rows = data.get("meta", {}), data["rows"]
    if not meta.get("complete", data.get("complete", False)) or any(r.get("infra") for r in rows):
        raise InputError(f"{path}: the run is not complete (interrupted, or rows lost to an unreachable API)")
    ids = [r["question_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise InputError(f"{path}: a question appears twice")
    return meta, rows


def check_models(p_meta: dict, a_meta: dict, model: str) -> None:
    bad = [f"pipeline {k} = {p_meta.get(k)!r}" for k in ("planner_model", "translator_model")
           if p_meta.get(k) is not None and p_meta.get(k) != model]
    if p_meta.get("planner_model") is None:
        bad.append("the pipeline file records no planner model")
    if a_meta.get("model") != model:
        bad.append(f"agent model = {a_meta.get('model')!r}")
    if bad:
        raise InputError(f"both systems must run {model}: " + "; ".join(bad))


def check_protocol(a_meta: dict, allow_unrecorded: bool) -> list[str]:
    """The registered settings the agent file does not record (an empty list for a file of Batch 114 or later)."""
    wrong = [f"{k} = {a_meta[k]!r}, registered {v!r}" for k, v in REGISTERED.items() if k in a_meta and a_meta[k] != v]
    if wrong:
        raise InputError("the agent file was not run under the registered protocol: " + "; ".join(wrong))
    missing = [k for k in REGISTERED if k not in a_meta]
    if missing and not allow_unrecorded:
        raise InputError("the agent file does not record " + ", ".join(missing) +
                         " (a file made before Batch 114); use --allow-unrecorded-protocol for the dev check only")
    return missing


# ----------------------------------------------------------------------------- the agent's answer for older files

def recovered_result(row: dict) -> ab.AgentResult | None:
    """The agent's answer read back from the transcript of a file made before Batch 114, or None when the
    final_answer call was cut in the file. A row with no answer gives an AgentResult without one."""
    if row.get("stop") != "answered":
        return ab.AgentResult(stop=row.get("stop") or "no_answer")
    for e in reversed(row.get("transcript") or []):
        if e.get("tool") == "final_answer":
            try:
                inp = json.loads(e.get("input") or "")
            except ValueError:
                return None
            return ab.AgentResult(kind=str(inp.get("kind", "")), values=list(inp.get("values") or []),
                                  number=inp.get("number"), stop="answered", reason=str(inp.get("reason") or ""))
    return None


def agent_view(row: dict, rec: dict) -> tuple[str, dict, bool]:
    """(classify outcome, row with an answer digest, whether the outcome had to be taken from the agent scorer)."""
    if "outcome_classify" in row:
        return row["outcome_classify"], row, False
    res = recovered_result(row)
    if res is None:
        return row["outcome"], row, True
    return ab.classify_as_pipeline(rec, res), {**row, "answer_digest": ab.answer_digest(res)}, False


# ----------------------------------------------------------------------------- per question

def per_question(p_rows: list[dict], a_rows: list[dict], questions: dict[str, dict]) -> dict:
    p_by, a_by = {r["question_id"]: r for r in p_rows}, {r["question_id"]: r for r in a_rows}
    if set(p_by) != set(a_by):
        only_p, only_a = sorted(set(p_by) - set(a_by)), sorted(set(a_by) - set(p_by))
        raise InputError(f"the two files cover different questions (pipeline only: {only_p[:5]}, agent only: {only_a[:5]})")
    missing = sorted(q for q in p_by if q not in questions)
    if missing:
        raise InputError(f"questions not in the questions file: {missing[:5]}")
    out = {}
    for q in sorted(p_by):
        rec, p, a = questions[q], p_by[q], a_by[q]
        a_out, a_row, fallback = agent_view(a, rec)
        p_grp, a_grp = group(p["outcome"]), group(a_out)
        out[q] = {"template": rec.get("template"), "strata": strata_of(rec),
                  "pipeline": {"group": p_grp, "ambiguity": match(p, rec) if p_grp == "silent" else None,
                               "tokens": tokens(p)},
                  "agent": {"group": a_grp, "ambiguity": match(a_row, rec) if a_grp == "silent" else None,
                            "tokens": tokens(a), "scorer_group": group(a["outcome"]), "not_recovered": fallback,
                            "repeats": a.get("answer_repeats")}}
    return out


# ----------------------------------------------------------------------------- rates, cost, the paired difference

def _rate(k: int, n: int) -> dict:
    ci = exact_interval(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci": list(ci) if ci else None}


def rates(qs: dict, ids: list[str], system: str) -> dict:
    c = Counter(qs[q][system]["group"] for q in ids)
    n = len(ids)
    amb = sum(1 for q in ids if qs[q][system]["group"] == "silent" and qs[q][system]["ambiguity"])
    out = {g: _rate(c[g], n) for g in GROUPS}
    out["silent_raw"] = out.pop("silent")
    out["silent"] = _rate(c["silent"] - amb, n)
    out["ambiguity"] = amb
    return out


def cost(qs: dict, ids: list[str], system: str, price_in: float, price_out: float) -> dict:
    n = len(ids) or 1
    tin = sum(qs[q][system]["tokens"][0] for q in ids)
    tout = sum(qs[q][system]["tokens"][1] for q in ids)
    return {"prompt_tokens_per_q": tin / n, "reply_tokens_per_q": tout / n, "tokens_per_q": (tin + tout) / n,
            "usd_per_q": (tin * price_in + tout * price_out) / 1e6 / n}


def _flags(qs: dict, ids: list[str], system: str, what: str) -> list[int]:
    if what == "correct":
        return [int(qs[q][system]["group"] == "correct") for q in ids]
    return [int(qs[q][system]["group"] == "silent" and not qs[q][system]["ambiguity"]) for q in ids]


def _nearest_rank(sorted_vals: list[float], p: float) -> float:
    return sorted_vals[max(0, math.ceil(p * len(sorted_vals)) - 1)]


def paired(qs: dict, ids: list[str], what: str, seed: int = SEED, resamples: int = RESAMPLES) -> dict:
    """Pipeline minus agent on ``what`` (correct | silent), with the method fixed on 2026-11-29."""
    p, a = _flags(qs, ids, "pipeline", what), _flags(qs, ids, "agent", what)
    n = len(ids)
    b = sum(1 for x, y in zip(p, a) if x and not y)
    c = sum(1 for x, y in zip(p, a) if y and not x)
    out = {"what": what, "n": n, "pipeline": sum(p), "agent": sum(a), "b": b, "c": c, "discordant": b + c,
           "difference_points": 100.0 * (b - c) / n if n else None}
    if b + c < BOOTSTRAP_FROM:
        ci = exact_interval(b, b + c)
        out.update(method="exact: sign test and Clopper-Pearson on b/(b+c)", sign_test_p=sign_test(b, c),
                   share_b=b / (b + c) if b + c else None, share_b_ci=list(ci) if ci else None)
    else:
        rng = random.Random(seed)
        d = [x - y for x, y in zip(p, a)]
        means = sorted(100.0 * sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
        out.update(method=f"paired percentile bootstrap, {resamples} resamples of questions, seed {seed}",
                   difference_ci_points=[_nearest_rank(means, 0.025), _nearest_rank(means, 0.975)])
    return out


def scorer_disagreements(qs: dict) -> list[dict]:
    return [{"question_id": q, "classify": v["agent"]["group"], "agent_scorer": v["agent"]["scorer_group"],
             "repeats": v["agent"]["repeats"]}
            for q, v in sorted(qs.items()) if v["agent"]["group"] != v["agent"]["scorer_group"]]


def analyse(p_rows: list[dict], a_rows: list[dict], questions: dict[str, dict], price_in: float = PRICE_IN,
            price_out: float = PRICE_OUT, seed: int = SEED) -> dict:
    qs = per_question(p_rows, a_rows, questions)
    groups: dict[str, list[str]] = defaultdict(list)
    for q, v in qs.items():
        groups[f"shape {v['template']}"].append(q)
        for s in v["strata"]:
            groups[s].append(q)
    order = sorted(g for g in groups if g.startswith("shape ")) + \
        [s for s in ("FC-O", "FC-A", "FC", "N1", "REPEAT", "all") if s in groups]
    table = {g: {"n": len(groups[g]), "pipeline": rates(qs, groups[g], "pipeline"), "agent": rates(qs, groups[g], "agent"),
                 "cost": {s: cost(qs, groups[g], s, price_in, price_out) for s in ("pipeline", "agent")}}
             for g in order}
    ids = sorted(qs)
    return {"status": "descriptive: outside H, L, T-a to T-c and every decision rule",
            "prices": {"in": price_in, "out": price_out, "read_on": PRICE_DATE},
            "table": table, "paired": [paired(qs, ids, "correct", seed), paired(qs, ids, "silent", seed)],
            "scorer_disagreements": scorer_disagreements(qs),
            "agent_rows_not_recovered": sorted(q for q, v in qs.items() if v["agent"]["not_recovered"])}


# ----------------------------------------------------------------------------- report

def _pct(r: dict) -> str:
    if not r["n"]:
        return "n/a"
    lo, hi = r["ci"]
    return f"{r['k']}/{r['n']} {100 * r['rate']:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def render(res: dict, unrecorded: list[str]) -> str:
    L = ["# Agent comparison (descriptive)", "", f"Status: {res['status']}.", "",
         "Both systems scored by run_slice.classify (set semantics). Silent after the ambiguity rule; raw beside.", ""]
    if unrecorded:
        L += [f"The agent file does not record: {', '.join(unrecorded)} (made before Batch 114).", ""]
    L += ["| group | n | system | correct | silent | silent raw | flagged | abstained |", "|---|---|---|---|---|---|---|---|"]
    for g, t in res["table"].items():
        for s in ("pipeline", "agent"):
            r = t[s]
            L.append(f"| {g} | {t['n']} | {s} | {_pct(r['correct'])} | {_pct(r['silent'])} | {_pct(r['silent_raw'])} | "
                     f"{_pct(r['flagged']) if s == 'pipeline' else '-'} | {_pct(r['abstained'])} |")
    pr = res["prices"]
    L += ["", f"Cost per question, all questions. Tokens are the primary measure; USD at the list prices read on "
              f"{pr['read_on']} ({pr['in']} and {pr['out']} USD per million prompt and reply tokens).", "",
          "| system | prompt tokens | reply tokens | tokens | USD |", "|---|---|---|---|---|"]
    for s, c in res["table"]["all"]["cost"].items():
        L.append(f"| {s} | {c['prompt_tokens_per_q']:.0f} | {c['reply_tokens_per_q']:.0f} | {c['tokens_per_q']:.0f} | "
                 f"{c['usd_per_q']:.6f} |")
    L += ["", "Paired difference, pipeline minus agent, all questions:", ""]
    for p in res["paired"]:
        line = (f"- {p['what']}: pipeline {p['pipeline']}, agent {p['agent']} of {p['n']}; b = {p['b']} (pipeline only), "
                f"c = {p['c']} (agent only); difference {p['difference_points']:+.1f} points; {p['method']}")
        if "sign_test_p" in p:
            ci = p["share_b_ci"]
            line += (f"; sign test p = {p['sign_test_p']:.4f}" if p["sign_test_p"] is not None else "; sign test not computed")
            line += (f"; b/(b+c) = {p['share_b']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
        else:
            lo, hi = p["difference_ci_points"]
            line += f"; 95% interval [{lo:+.1f}, {hi:+.1f}] points"
        L.append(line)
    d = res["scorer_disagreements"]
    L += ["", f"Agent rows on which classify and the agent's own scorer give different groups: {len(d)}"]
    L += [f"- {x['question_id']}: classify {x['classify']}, agent scorer {x['agent_scorer']}, repeated items {x['repeats']}"
          for x in d]
    if res["agent_rows_not_recovered"]:
        L += ["", f"Agent rows whose answer could not be read back from the file (the agent scorer's outcome used): "
                  f"{len(res['agent_rows_not_recovered'])}: {', '.join(res['agent_rows_not_recovered'])}"]
    return "\n".join(L)


def load_questions(path: str) -> dict[str, dict]:
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["question_id"]] = rec
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline", required=True, help="the pipeline's result file (run 1 of the registered runs)")
    ap.add_argument("--agent", required=True, help="the Python-tool agent's result file")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--allow-unrecorded-protocol", action="store_true",
                    help="accept an agent file made before Batch 114 (dev check only); what it does not record is listed")
    ap.add_argument("--out", help="write the full result as JSON to a new file (an existing file is refused)")
    args = ap.parse_args(argv)
    if args.out and Path(args.out).exists():
        # Batch 115b: on 2026-11-29 a mistyped --out overwrote two raw result files of the cp1b runs
        print(f"refused: {args.out} already exists; --out never overwrites a file (a result file could be lost). "
              f"Name a new file.", file=sys.stderr)
        return EXIT_INPUT
    try:
        p_meta, p_rows = load_run(args.pipeline)
        a_meta, a_rows = load_run(args.agent)
        check_models(p_meta, a_meta, args.model)
        unrecorded = check_protocol(a_meta, args.allow_unrecorded_protocol)
        res = analyse(p_rows, a_rows, load_questions(args.questions))
    except (InputError, OSError, KeyError, ValueError) as ex:
        print(f"refused: {ex}", file=sys.stderr)
        return EXIT_INPUT
    res["agent_protocol_unrecorded"] = unrecorded
    print(render(res, unrecorded))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
