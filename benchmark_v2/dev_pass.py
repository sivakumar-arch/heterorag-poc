"""
benchmark_v2/dev_pass.py
========================
The detection analysis of the pre-registration (P1), saved as a script so that every number can be regenerated
from the result files with no model call. Used on the dev files (section 11) and, unchanged, on the fresh files.

Detectors, scored on the recorded rows (Batch 111 labels, v1.8 queue):

  C0     identifier column renamed only (validator rule; SQL only: the validator applies C0 to SQL queries only),
         replayed on each recorded SQL query with C0 on
  R1..R5, R7   the static checks on the recorded query of every retrieve step, each alone
  S      the registered static set: C0, R1 to R5 and R7
  R1-R5  the column labelled "S" before Batch 111
  R6     literal coverage (plan level, in-sample, replay-only; not in S or F)
  C5     run-time containment counter `outside_bound` > 0 on a step in the C5 scope (step records)
  C6     empty-bind probe, from a C6 replay report (``c6_replay --out``, per-row status); not scored without one
  F      the frozen set: S, C5 and C6
  design-clean  C0, R1, R4, R7 and C5
  T1, T2, T3 and T = T1|T2|T3   the trivial detectors
  S+ (S and R6) and ALL (S+, T1, T2, T3, C5), kept for continuity

Classes: silent rows (outcome `wrong` or `partial_violated`) less the ambiguity cases (an exact match with a stored
alternative gold, ``ambiguity.match``) and, in a second table, less the questions listed as oracle errors; correct
rows split into FA_ne (non-empty gold) and FA_e (N1 rows answered correctly); FA_q = (1 - q) FA_ne + q FA_e for
q = 0, 2, 5 and 10%. Strata from the question records: FC-O (H1 to H4), FC-A (S1, S2), FC (both), REPEAT, N1.

Pooled over the ladder rungs at temperature 0 (files of other models and files flagged as default sampling are
reported beside): the unit is the question (a question detected if the detector fires on its silent row in any
rung; a false alarm if it fires on its correct row in any rung), with row counts beside; patterns
(``pattern_key``) counted once across rungs, a pattern detected if the detector fires on at least half of its
cases. Exact (Clopper-Pearson) 95% intervals. The registered outputs: n (distinct ladder patterns on FIRST-CONTACT)
against L = 5, decidable or not, and the pattern table when not; the dominance rule T-c at q = 5% (F against T);
FIRST-CONTACT patterns detected by F only, T only, both and neither, with the exact two-sided sign test on the
discordant patterns (descriptive).

    python -m benchmark_v2.dev_pass data/t0_*_cost_1.json --questions data/questions_v2_dev_classD_cp1b.final.jsonl \\
        --c6 data/c6_replay_t0_c.json --out data/dev_pass_t0.json

Scope of T2 and C5 (Batch 99): ``plan.containment_applies``; ``--scope wide`` gives the rule before Batch 99. The
origin of each bind is read from the step records (``bind_origin``) or, for older files, derived.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from benchmark_v2.replay_checks import outcome_class
from heterorag.federation import BIND_ORIGIN_PLANNER, BIND_ORIGIN_POLICY, Plan, containment_applies
from heterorag.federation.semantic_checks import Signatures, candidate_errors, literal_coverage_errors

CHECKS = ("R1", "R2", "R3", "R4", "R5", "R7")
DETECTORS = ("F", "S", "design-clean", "T", "T1", "T2", "T3", "C0", "R1", "R2", "R3", "R4", "R5", "R7", "C5", "C6",
             "R6", "R1-R5", "S+", "ALL")
LABEL = {"C0": "C0 (SQL only)"}
SCOPES = ("narrow", "wide")
L_PATTERNS = 5                           # registered: L = 5 distinct ladder patterns on FIRST-CONTACT
Q_GRID = (0.0, 0.02, 0.05, 0.10)
Q_DOMINANCE = 0.05
FC_O, FC_A = ("H1", "H2", "H3", "H4", "H4P"), ("S1", "S2")
STRATA = ("FC-O", "FC-A", "FC", "REPEAT", "N1", "all")


def _plan(row: dict):
    d = row.get("executed_plan") or row.get("plan")
    if not d:
        return None
    try:
        return Plan.from_dict(d if "steps" in d else {"steps": d}, trust_origin=True)
    except Exception:
        return None


def bind_origins(row: dict) -> dict[str, str]:
    """step id -> who wrote its bind, for every bound step of the plan that ran. Read from the step records when they
    carry it (Batch 99 on); otherwise derived: with an executed plan, a bound step that the planner's plan does not
    bind was bound by the bind planner (``bindplan`` never binds a step the planner already bound); without one,
    the plan that ran is the planner's."""
    plan = _plan(row)
    if plan is None:
        return {}
    recorded = {r["step"]: r["bind_origin"] for r in row.get("step_records") or [] if r.get("bind_origin")}
    raw = row.get("plan") or {}
    steps = raw.get("steps", []) if isinstance(raw, dict) else raw
    planner_bound = {str(d.get("id")) for d in steps if isinstance(d, dict) and d.get("bind")}
    has_executed = bool(row.get("executed_plan"))
    out: dict[str, str] = {}
    for s in plan.steps:
        if s.bind is None:
            continue
        if s.id in recorded:
            out[s.id] = recorded[s.id]
        elif has_executed and s.id not in planner_bound:
            out[s.id] = BIND_ORIGIN_POLICY
        else:
            out[s.id] = BIND_ORIGIN_PLANNER
    return out


def _with_origins(plan, origins: dict[str, str]):
    return plan if plan is None else Plan(tuple(
        replace(s, bind=replace(s.bind, origin=origins.get(s.id, s.bind.origin))) if s.bind is not None else s
        for s in plan.steps))


def in_scope(step, scope: str = "narrow") -> bool:
    """Whether T2 and C5 consider this step: the registered scope (``narrow``) or the rule before Batch 99."""
    if scope == "wide":
        return step.bind is not None and step.output == step.bind.entity
    return containment_applies(step)


# ---------------------------------------------------------------------------- one row

def or3(*vals):
    """Three-valued union: fires if any part fires; not scored if no part fires and some part is not scored."""
    if any(v is True for v in vals):
        return True
    if any(v is None for v in vals):
        return None
    return False


_CATALOGUE = None


def _catalogue():
    global _CATALOGUE
    if _CATALOGUE is None:
        from heterorag.federation.contract import poc_catalogue
        _CATALOGUE = poc_catalogue()
    return _CATALOGUE


def c0_fires(step, query: str) -> bool:
    """C0 replayed (decision D2 of 2026-11-28): the recorded SQL query, run through the step validator with C0 on,
    gives an error it does not give with C0 off. The validator applies C0 to SQL queries only."""
    from heterorag.federation.step_validator import check_sql
    if getattr(step.store, "value", step.store) != "sql" or not str(query).strip():
        return False
    cat = _catalogue()
    try:
        loose = set(check_sql(step, query, cat, strict_alias=False))
        strict = set(check_sql(step, query, cat, strict_alias=True))
    except Exception:                     # a query the validator cannot read: C0 says nothing about it
        return False
    return bool(strict - loose)


C6_STATUS = {"fired": True, "passed": False, "no_scope": False, "unscored": None, "skipped": None}


def fired(row: dict, sigs: Signatures, scope: str = "narrow", c6: str | None = None,
          c6_given: bool = False) -> tuple[dict[str, bool | None], dict[str, list[str]]]:
    """(detector -> fired, or None when not scorable; detector -> reasons). ``scope`` applies to T2 and C5. ``c6`` is
    the row's status in a C6 replay report (``c6_replay``); without a report (``c6_given`` false) C6 and F are not
    scored."""
    plan, queries = _plan(row), row.get("queries") or {}
    plan = _with_origins(plan, bind_origins(row))
    why: dict[str, list[str]] = {}
    res: dict[str, bool | None] = {}
    if plan is not None and queries:
        per = {c: False for c in CHECKS}
        c0 = False
        for sid, text in queries.items():
            st = plan.by_id().get(sid)
            if st is None or not text:
                continue
            found = candidate_errors(st, str(text), sigs)
            for c in CHECKS:
                if found[c]:
                    per[c] = True
                    why.setdefault(c, []).append(sid)
            if c0_fires(st, str(text)):
                c0 = True
                why.setdefault("C0", []).append(sid)
        res.update(per)
        res["C0"] = c0
    else:
        for c in CHECKS + ("C0",):
            res[c] = None
    res["R1-R5"] = None if res["R1"] is None else any(res[c] for c in ("R1", "R2", "R3", "R4", "R5"))
    res["S"] = None if res["R1"] is None else bool(res["R1-R5"] or res["R7"] or res["C0"])
    if queries:
        errs = literal_coverage_errors(row.get("text", ""), queries)
        res["R6"] = bool(errs)
        if errs:
            why["R6"] = errs
    else:
        res["R6"] = None
    res["S+"] = None if res["S"] is None else bool(res["S"] or res["R6"])

    dg, recs = row.get("answer_digest"), row.get("step_records")
    res["T1"] = None if not dg else bool(dg.get("type") == "ids" and dg.get("size") == 0 and row.get("guarantee") == "exact")
    if recs and plan is not None:
        by = {r["step"]: r for r in recs}
        t2 = t3 = False
        for st in plan.steps:
            rec = by.get(st.id)
            if rec is None:
                continue
            if st.bind is None:
                if rec.get("status") == "complete" and rec.get("value_size") == 0:
                    t3 = True
                    why.setdefault("T3", []).append(st.id)
            elif in_scope(st, scope):
                src = by.get(st.bind.input)
                if src is not None and (rec.get("value_size") or 0) > (src.get("value_size") or 0):
                    t2 = True
                    why.setdefault("T2", []).append(st.id)
        res["T2"], res["T3"] = t2, t3
        scoped = {st.id for st in plan.steps if st.bind is not None and in_scope(st, scope)}
        res["C5"] = any((r.get("outside_bound") or 0) > 0 for r in recs if r.get("step") in scoped)
        if res["C5"]:
            why["C5"] = [r["step"] for r in recs if r.get("step") in scoped and (r.get("outside_bound") or 0) > 0]
    else:
        res["T2"] = res["T3"] = res["C5"] = None
    triv = [res[k] for k in ("T1", "T2", "T3")]
    res["T"] = res["T1|T2|T3"] = None if all(v is None for v in triv) else any(v for v in triv)
    allv = [res[k] for k in ("S+", "T1", "T2", "T3", "C5")]
    res["ALL"] = None if all(v is None for v in allv) else any(v for v in allv)
    res["C6"] = C6_STATUS.get(c6) if c6_given else None
    if res["C6"]:
        why["C6"] = ["fired"]
    res["F"] = or3(res["S"], res["C5"], res["C6"]) if c6_given else None
    res["design-clean"] = or3(res["C0"], res["R1"], res["R4"], res["R7"], res["C5"])
    return res, why


# ---------------------------------------------------------------------------- classes and strata

def base_stratum(rec: dict | None) -> str:
    if rec is None:
        return "all"
    if rec.get("control") == "N1":
        return "N1"
    t = rec.get("template")
    return "FC-O" if t in FC_O else "FC-A" if t in FC_A else "REPEAT"


def strata_of(rec: dict | None) -> list[str]:
    b = base_stratum(rec)
    if b == "all":
        return ["all"]
    return [b] + (["FC"] if b in ("FC-O", "FC-A") else []) + ["all"]


def row_class(row: dict, rec: dict | None) -> str:
    """silent | ambiguity | correct_ne | correct_e | other. Ambiguity: a silent row whose answer equals a stored
    alternative gold (``ambiguity.match``); correct_e: an N1 row answered correctly (empty gold)."""
    cls = outcome_class(row)
    if cls == "silent":
        if rec is not None:
            from benchmark_v2.ambiguity import match
            if match(row, rec) is not None:
                return "ambiguity"
        return "silent"
    if cls == "correct":
        return "correct_e" if base_stratum(rec) == "N1" else "correct_ne"
    return "other"


# ---------------------------------------------------------------------------- statistics

def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space (no third-party library: the repository declares
    none for statistics, Batch 111b)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
             for i in range(k + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def _solve(f, target: float) -> float:
    """The p in [0, 1] with f(p) = target for f decreasing in p, by bisection to 1e-12."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return (lo + hi) / 2


def exact_interval(k: int, n: int) -> tuple[float, float] | None:
    """Clopper-Pearson 95% interval: the lower limit solves P(X >= k) = 0.025, the upper P(X <= k) = 0.025."""
    if n == 0:
        return None
    lo = 0.0 if k == 0 else _solve(lambda p: -(1 - _binom_cdf(k - 1, n, p)), -0.025)
    hi = 1.0 if k == n else _solve(lambda p: _binom_cdf(k, n, p), 0.025)
    return lo, hi


def fa_q(ne: tuple[int, int], e: tuple[int, int], q: float) -> float | None:
    """(1 - q) FA_ne + q FA_e; at q = 0 FA_ne alone; None when a needed part has no rows."""
    if ne[1] == 0:
        return None
    if q == 0:
        return ne[0] / ne[1]
    if e[1] == 0:
        return None
    return (1 - q) * ne[0] / ne[1] + q * e[0] / e[1]


def sign_test(a: int, b: int) -> float | None:
    """Exact two-sided sign test on discordant counts a and b: twice the smaller tail of Binomial(a + b, 1/2),
    at most 1 (for p = 1/2 the same as summing the outcomes no more likely than the one observed)."""
    if a + b == 0:
        return None
    n, k = a + b, min(a, b)
    return min(1.0, 2 * _binom_cdf(k, n, 0.5))


# ---------------------------------------------------------------------------- per file

def score_file(rows: list[dict], sigs: Signatures, questions: dict | None, scope: str, c6: dict | None,
               oracle_errors: set[str]) -> dict:
    """Per stratum and detector: rows fired over rows scored, for silent (all and less oracle errors), FA_ne and
    FA_e; and per row the detector results (for the pooled analysis)."""
    stats: dict = defaultdict(lambda: defaultdict(Counter))
    per_row = []
    for r in rows:
        rec = (questions or {}).get(r.get("question_id"))
        cls = row_class(r, rec)
        status = (c6 or {}).get(r.get("question_id"))
        res, why = fired(r, sigs, scope, status if c6 is not None else None, c6 is not None)
        per_row.append({"question_id": r.get("question_id"), "class": cls, "rec": rec, "res": res, "why": why,
                        "row": r, "oracle_error": r.get("question_id") in oracle_errors})
        keys = {"silent": ["silent"] + ([] if r.get("question_id") in oracle_errors else ["silent_x"]),
                "correct_ne": ["ne"], "correct_e": ["e"]}.get(cls, [])
        for st in strata_of(rec):
            stats[st]["n"][cls] += 1
            for d in DETECTORS:
                for k in keys:
                    v = res.get(d)
                    if v is None:
                        stats[st][d]["u_" + k] += 1
                    else:
                        stats[st][d]["n_" + k] += 1
                        stats[st][d][k] += bool(v)
    return {"stats": stats, "rows": per_row}


def _frac(c: Counter, k: str) -> tuple[int, int]:
    return c[k], c["n_" + k]


def render_file(name: str, sf: dict, oracle_errors: bool) -> list[str]:
    stats = sf["stats"]
    present = [s for s in STRATA if s in stats]
    bases = [s for s in present if s not in ("FC", "all")]
    show = [s for s in present if s in bases or (s == "FC" and {"FC-O", "FC-A"} <= set(bases))
            or (s == "all" and len(bases) > 1)]
    out = [f"{name}"]
    for st in show:
        n = stats[st]["n"]
        out.append(f"  [{st}] rows {sum(n.values())}: silent {n['silent']}, ambiguity {n['ambiguity']}, "
                   f"correct {n['correct_ne']} (non-empty gold) + {n['correct_e']} (N1), other {n['other']}")
        for d in DETECTORS:
            c = stats[st][d]
            s, ne, e = _frac(c, "silent"), _frac(c, "ne"), _frac(c, "e")
            qs = " ".join("-" if v is None else f"{v:.3f}" for v in (fa_q(ne, e, q) for q in Q_GRID))
            note = ""
            u = c["u_silent"] + c["u_ne"] + c["u_e"]
            if u:
                note = f"  (not scored: {c['u_silent']} silent, {c['u_ne'] + c['u_e']} correct)"
            xs = f" excl. oracle errors {c['silent_x']}/{c['n_silent_x']}" if oracle_errors else ""
            out.append(f"    {LABEL.get(d, d):14s} silent {s[0]}/{s[1]}{xs}  FA_ne {ne[0]}/{ne[1]}  "
                       f"FA_e {e[0]}/{e[1]}  FA_q(0,2,5,10%) {qs}{note}")
    return out


# ---------------------------------------------------------------------------- pooled over ladder rungs

def pooled(files: list[dict]) -> dict:
    """Question-level counts per stratum and detector, row counts beside, and patterns over the given files (the
    ladder rungs at temperature 0)."""
    from benchmark_v2.pattern_key import pattern_key
    q_rows: dict[str, list[dict]] = defaultdict(list)
    for sf in files:
        for x in sf["rows"]:
            q_rows[x["question_id"]].append(x)
    out: dict = {"questions": {}, "rows": {}, "patterns": {}}
    for st in STRATA:
        qd: dict = {}
        rd: dict = {}
        for d in DETECTORS:
            qc, rc = Counter(), Counter()
            for qid, xs in q_rows.items():
                if st not in strata_of(xs[0]["rec"]):
                    continue
                for cls, key in (("silent", "silent"), ("correct_ne", "ne"), ("correct_e", "e")):
                    mine = [x for x in xs if x["class"] == cls]
                    if not mine:
                        continue
                    vals = [x["res"].get(d) for x in mine]
                    for v in vals:
                        if v is not None:
                            rc["n_" + key] += 1
                            rc[key] += bool(v)
                    scored = [v for v in vals if v is not None]
                    if scored:
                        qc["n_" + key] += 1
                        qc[key] += any(scored)
                    if cls == "silent":
                        keep = [x["res"].get(d) for x in mine if not x["oracle_error"] and x["res"].get(d) is not None]
                        if keep:
                            qc["n_silent_x"] += 1
                            qc["silent_x"] += any(keep)
            if qc or rc:
                qd[d], rd[d] = qc, rc
        if qd:
            out["questions"][st], out["rows"][st] = qd, rd
    cases: dict[tuple, list[dict]] = defaultdict(list)
    for sf in files:
        for x in sf["rows"]:
            if x["class"] == "silent" and not x["row"].get("semantic_checks"):
                r = dict(x["row"])
                r.setdefault("template", (x["rec"] or {}).get("template", "?"))
                cases[pattern_key(r, x["rec"])].append(x)
    for key, xs in cases.items():
        det = {}
        for d in DETECTORS:
            vals = [x["res"].get(d) for x in xs if x["res"].get(d) is not None]
            det[d] = None if not vals else 2 * sum(bool(v) for v in vals) >= len(vals)
        out["patterns"][key] = {"stratum": base_stratum(xs[0]["rec"]), "cases": len(xs), "detected": det,
                                "questions": sorted({x["question_id"] for x in xs})}
    return out


def registered_outputs(pool: dict) -> dict:
    """n against L; T-c at q = 5%; F only, T only, both, neither on FIRST-CONTACT patterns, with the sign test."""
    fc = {k: v for k, v in pool["patterns"].items() if v["stratum"] in ("FC-O", "FC-A")}
    n = len(fc)
    res: dict = {"n": n, "L": L_PATTERNS, "decidable": n >= L_PATTERNS}
    both = f_only = t_only = neither = 0
    for v in fc.values():
        f, t = bool(v["detected"].get("F")), bool(v["detected"].get("T"))
        both += f and t
        f_only += f and not t
        t_only += t and not f
        neither += not f and not t
    res["discordant"] = {"F only": f_only, "T only": t_only, "both": both, "neither": neither,
                         "sign test p (two-sided, descriptive)": sign_test(f_only, t_only),
                         "F scored": all(v["detected"].get("F") is not None for v in fc.values())}
    qa = pool["questions"].get("all", {})
    faq = {}
    for d in ("F", "T"):
        c = qa.get(d, Counter())
        ne = (sum(pool["questions"].get(s, {}).get(d, Counter())["ne"] for s in ("FC", "REPEAT")),
              sum(pool["questions"].get(s, {}).get(d, Counter())["n_ne"] for s in ("FC", "REPEAT")))
        e = (c["e"], c["n_e"])
        faq[d] = fa_q(ne, e, Q_DOMINANCE)
    det = {d: (sum(bool(v["detected"].get(d)) for v in fc.values()) / n if n else None) for d in ("F", "T")}
    if not res["decidable"]:
        tc = "not evaluable (n below L)"
    elif any(v is None for v in faq.values()) or not res["discordant"]["F scored"]:
        tc = "not evaluable (FA_q at 5% or F not scored)"
    else:
        ok = det["F"] >= det["T"] and faq["F"] <= faq["T"] and (det["F"] > det["T"] or faq["F"] < faq["T"])
        tc = "met" if ok else "not met"
    res["T-c"] = {"q": Q_DOMINANCE, "detection (FC patterns)": det, "FA_q": faq, "verdict": tc}
    res["table"] = None if res["decidable"] else [
        {"pattern": list(k), "cases": v["cases"], "fires": [d for d in DETECTORS if v["detected"].get(d)]}
        for k, v in sorted(fc.items(), key=lambda kv: -kv[1]["cases"])]
    return res


def _shown(v) -> str:
    """A value for the printed report: "not computed" where the JSON report holds None (Batch 121, display only)."""
    return "not computed" if v is None else str(v)


def _ci(k: int, n: int) -> str:
    ci = exact_interval(k, n)
    return f"{k}/{n}" + ("" if ci is None else f" [{ci[0]:.3f}, {ci[1]:.3f}]")


def render_pool(title: str, pool: dict, with_l: bool) -> list[str]:
    out = [title]
    for st in STRATA:
        if st not in pool["questions"]:
            continue
        out.append(f"  [{st}] unit: question (row counts beside)")
        for d in DETECTORS:
            qc, rc = pool["questions"][st].get(d, Counter()), pool["rows"][st].get(d, Counter())
            out.append(f"    {LABEL.get(d, d):14s} silent {_ci(qc['silent'], qc['n_silent'])} (rows "
                       f"{rc['silent']}/{rc['n_silent']})  FA_ne {_ci(qc['ne'], qc['n_ne'])} (rows {rc['ne']}/{rc['n_ne']})"
                       f"  FA_e {_ci(qc['e'], qc['n_e'])} (rows {rc['e']}/{rc['n_e']})")
    pats = pool["patterns"]
    for st in ("FC", "REPEAT", "all"):
        sel = [v for v in pats.values() if st == "all" or v["stratum"] == st
               or (st == "FC" and v["stratum"] in ("FC-O", "FC-A"))]
        if not sel:
            continue
        out.append(f"  patterns [{st}]: {len(sel)} (" + ", ".join(
            f"{LABEL.get(d, d)} {_ci(sum(bool(v['detected'].get(d)) for v in sel), sum(v['detected'].get(d) is not None for v in sel))}"
            for d in ("F", "S", "design-clean", "T", "C5", "C6")) + ")")
    if with_l:
        reg = registered_outputs(pool)
        out.append(f"  n = {reg['n']} distinct ladder patterns on FIRST-CONTACT at temperature 0, L = {reg['L']}: "
                   f"{'decidable' if reg['decidable'] else 'not decidable'}")
        if reg["table"] is not None:
            out.append("  pattern table (no intervals):" + ("" if reg["table"] else " none (no FIRST-CONTACT pattern)"))
            for t in reg["table"]:
                out.append(f"    {t['cases']:3d} cases  {' | '.join(map(str, t['pattern']))}  fires: {', '.join(t['fires']) or 'none'}")
        tc = reg["T-c"]
        out.append(f"  T-c at q = 5%: {tc['verdict']}; detection F {_shown(tc['detection (FC patterns)']['F'])}, "
                   f"T {_shown(tc['detection (FC patterns)']['T'])}; FA_q F {_shown(tc['FA_q']['F'])}, "
                   f"T {_shown(tc['FA_q']['T'])}")
        dc = reg["discordant"]
        out.append(f"  FIRST-CONTACT patterns (descriptive): F only {dc['F only']}, T only {dc['T only']}, both "
                   f"{dc['both']}, neither {dc['neither']}; exact two-sided sign test p = "
                   f"{_shown(dc['sign test p (two-sided, descriptive)'])}")
    return out


# ---------------------------------------------------------------------------- command line

def _load_c6(path: str) -> dict[str, dict[str, str]]:
    """file name -> question id -> C6 status, from a ``c6_replay`` report with per-row status (Batch 111)."""
    rep = json.loads(Path(path).read_text())
    out = {}
    for f, entry in (rep.get("files") or {}).items():
        if "row_status" not in entry:
            raise ValueError(f"{path}: no per-row status for {f} (re-run c6_replay from Batch 111 on)")
        out[Path(f).name] = entry["row_status"]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--questions", help="the question file the runs used (strata, N1, ambiguity, patterns)")
    ap.add_argument("--c6", help="a c6_replay report with per-row status (C6 and F are not scored without one)")
    ap.add_argument("--oracle-errors", help="question ids the readers classed as oracle errors (one per line)")
    ap.add_argument("--default-sampling", action="append", default=[],
                    help="a file run at the model's default sampling (repeat the flag per file); its patterns are "
                         "reported apart and never count toward L")
    ap.add_argument("--show", choices=["correct", "silent", "other"], help="print per-row detail for this class")
    ap.add_argument("--scope", choices=SCOPES, default="narrow",
                    help="scope of T2 and C5: narrow (registered, Batch 99) or wide (the rule before Batch 99)")
    ap.add_argument("--out", help="JSON report")
    args = ap.parse_args(argv)
    from benchmark_v2.fa_tally import attribution, repeated_files
    repeats = repeated_files(args.files)
    if repeats:
        for m in repeats:
            print(f"refused, a file is given twice: {m}", file=sys.stderr)
        return 2
    try:
        questions = None
        if args.questions:
            questions = {r["question_id"]: r for r in (json.loads(x) for x in
                         Path(args.questions).read_text().splitlines() if x.strip())}
        c6 = _load_c6(args.c6) if args.c6 else None
        oracle_errors = set()
        if args.oracle_errors:
            oracle_errors = {x.strip() for x in Path(args.oracle_errors).read_text().splitlines() if x.strip()}
        data = {f: json.loads(Path(f).read_text()) for f in args.files}
    except (OSError, ValueError, KeyError) as ex:
        print(f"cannot read the inputs ({type(ex).__name__}: {ex})", file=sys.stderr)
        return 2
    unknown = [f for f in args.default_sampling if f not in data]
    if unknown:
        print(f"--default-sampling names files not given: {unknown}", file=sys.stderr)
        return 2
    sigs = Signatures.poc()
    ladder_t0, ladder_default, report = [], [], {"files": {}, "pooled": {}}
    for f, d in data.items():
        group, model = attribution(d.get("meta") or {})
        c6f = None if c6 is None else c6.get(Path(f).name, {})
        sf = score_file(d.get("rows") or [], sigs, questions, args.scope, c6f, oracle_errors)
        default = f in args.default_sampling
        tag = f"{group}{', default sampling' if default else ''}{'' if group == 'ladder' else ', beside the pool'}"
        for line in render_file(f"{Path(f).name}: {model or '?'} ({tag})", sf, bool(oracle_errors)):
            print(line)
        if args.show:
            for x in sf["rows"]:
                if x["class"].startswith(args.show):
                    fired_ = [d for d in DETECTORS if x["res"].get(d)]
                    print(f"    {x['question_id']}: {', '.join(fired_) or 'nothing fired'}"
                          + (f"  {json.dumps(x['why'])}" if x["why"] else ""))
        if group == "ladder":
            (ladder_default if default else ladder_t0).append(sf)
        report["files"][f] = {"group": group, "model": model, "default_sampling": default,
                              "stats": {st: {d: dict(c) for d, c in v.items()} for st, v in sf["stats"].items()}}
    for title, files, with_l, key in (("POOLED: ladder rungs at temperature 0", ladder_t0, True, "ladder_t0"),
                                      ("POOLED: ladder rungs at default sampling (patterns never count toward L)",
                                       ladder_default, False, "ladder_default")):
        if not files:
            continue
        pool = pooled(files)
        for line in render_pool(title, pool, with_l and questions is not None):
            print(line)
        report["pooled"][key] = {
            "questions": {st: {d: dict(c) for d, c in v.items()} for st, v in pool["questions"].items()},
            "rows": {st: {d: dict(c) for d, c in v.items()} for st, v in pool["rows"].items()},
            "patterns": [{"key": list(k), **v} for k, v in pool["patterns"].items()],
            "registered": registered_outputs(pool) if with_l and questions is not None else None}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, default=str))
        print(f"report written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
