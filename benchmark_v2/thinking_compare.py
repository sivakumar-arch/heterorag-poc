"""
benchmark_v2/thinking_compare.py
================================
The conditional Gemma thinking-on run against the thinking-off outcome of the same questions (Batch 116b;
pre-registration v1.7, section 4; decisions D3 and D5 of 2026-11-29). Descriptive: outside every decision rule, L, H
and T-a to T-c.

    python -m benchmark_v2.thinking_compare --off data/w1a_gemma4_off.json --on data/w1a_gemma4_think.json \\
        --manifest data/thinking_set.jsonl.manifest.json

It refuses a thinking-on file that was not run as registered (Gemma 4 31B on both roles, thinking on, the checks off,
reply bonus 4,000 so the limits are 6,000 and 5,500, Ollama timeout 1,800 s, one retry) or that does not cover
exactly the questions of the manifest (``thinking_set``), and a thinking-off file that is not the one the manifest
was drawn from.

Classes. With thinking off, each question's group (correct, silent, flagged, abstained). With thinking on, the same
groups, except that a question with a reply stopped at the token limit or a call refused by the context guard is the
class ``limit_stop``: listed apart and not scored as a model error (D3). Two questions are asked of the paired table:
- fixed: of the questions not correct with thinking off, how many are correct with it on;
- broken: of the 30 drawn correct questions, how many are wrong, flagged or abstained with it on (D5); a limit stop is
  not counted as broken.
Each share with its exact (Clopper-Pearson) 95% interval; for none broken the upper limit is the one that matters.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from benchmark_v2.dev_pass import exact_interval
from benchmark_v2.repeat_summary import group
from benchmark_v2.thinking_set import GEMMA, InputError, load_off

REGISTERED_ON = {"bonus": "4000", "planner_max_tokens": 6000, "translator_max_tokens": 5500, "ollama_timeout": 1800,
                 "max_retries": 1}


def load_on(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text())
    meta, rows = data.get("meta", {}), data["rows"]
    prov = meta.get("providers") or {}
    bad = [f"{k} = {meta.get(k)!r}" for k in ("planner_model", "translator_model") if meta.get(k) != GEMMA]
    if str(meta.get("ollama_think")).lower() != "true":
        bad.append(f"ollama_think = {meta.get('ollama_think')!r} (thinking must be on)")
    if meta.get("semantic_checks"):
        bad.append("the semantic checks were on")
    if str(meta.get("reply_bonus")) != REGISTERED_ON["bonus"]:
        bad.append(f"reply_bonus = {meta.get('reply_bonus')!r}")
    for role, limit in (("planner", REGISTERED_ON["planner_max_tokens"]), ("translator", REGISTERED_ON["translator_max_tokens"])):
        p = prov.get(role) or {}
        if p.get("max_tokens") != limit:
            bad.append(f"{role} reply limit = {p.get('max_tokens')!r}")
        if p.get("ollama_timeout") != REGISTERED_ON["ollama_timeout"]:
            bad.append(f"{role} Ollama timeout = {p.get('ollama_timeout')!r}")
        if p.get("max_retries") != REGISTERED_ON["max_retries"]:
            bad.append(f"{role} retries = {p.get('max_retries')!r}")
    if not meta.get("complete") or any(r.get("infra") for r in rows):
        bad.append("the run is not complete")
    if bad:
        raise InputError(f"{path} was not run as the registered thinking-on run: " + "; ".join(bad))
    return rows


def on_class(row: dict) -> str:
    if int(row.get("limit_stops") or 0) > 0 or row.get("context_refusal"):
        return "limit_stop"
    return group(row["outcome"])


def compare(off_rows: list[dict], on_rows: list[dict], manifest: dict) -> dict:
    ids = set(manifest["subset"])
    off_by = {r["question_id"]: r for r in off_rows}
    on_by = {r["question_id"]: r for r in on_rows}
    if set(on_by) != ids:
        raise InputError(f"the thinking-on file covers {len(on_by)} questions, the manifest {len(ids)}; they must be the same")
    missing = sorted(q for q in ids if q not in off_by)
    if missing:
        raise InputError(f"questions of the manifest missing from the thinking-off file: {missing[:5]}")
    changed = [q for q in manifest["correct_drawn"] if group(off_by[q]["outcome"]) != "correct"] + \
              [q for q in manifest["not_correct"] if group(off_by[q]["outcome"]) == "correct"]
    if changed:
        raise InputError(f"the thinking-off file is not the one the manifest was drawn from (outcomes differ: {changed[:5]})")
    per = {q: {"off": group(off_by[q]["outcome"]), "on": on_class(on_by[q]),
               "limit_stops": int(on_by[q].get("limit_stops") or 0), "context_refusal": bool(on_by[q].get("context_refusal"))}
           for q in sorted(ids)}
    nc, cr = manifest["not_correct"], manifest["correct_drawn"]
    fixed = [q for q in nc if per[q]["on"] == "correct"]
    broken = [q for q in cr if per[q]["on"] in ("silent", "flagged", "abstained")]
    stops = [q for q in sorted(ids) if per[q]["on"] == "limit_stop"]

    def share(k, n):
        ci = exact_interval(k, n)
        return {"k": k, "n": n, "ci": list(ci) if ci else None}
    return {"status": "descriptive: outside every decision rule, L, H and T-a to T-c",
            "table": {f"{o} -> {n}": c for (o, n), c in sorted(Counter((v["off"], v["on"]) for v in per.values()).items())},
            "fixed": {**share(len(fixed), len(nc)), "questions": fixed,
                      "not_fixed_limit_stop": [q for q in nc if per[q]["on"] == "limit_stop"]},
            "broken": {**share(len(broken), len(cr)), "questions": broken,
                       "limit_stop_not_counted": [q for q in cr if per[q]["on"] == "limit_stop"]},
            "limit_stops": stops, "per_question": per}


def _ci(s: dict) -> str:
    return f"[{100 * s['ci'][0]:.1f}, {100 * s['ci'][1]:.1f}]" if s["ci"] else "n/a"


def render(res: dict) -> str:
    f, b = res["fixed"], res["broken"]
    L = ["# Gemma 4 31B: thinking on against thinking off (descriptive)", "", f"Status: {res['status']}.", "",
         "| thinking off -> thinking on | questions |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in res["table"].items()]
    L += ["", f"Fixed: {f['k']} of {f['n']} questions not correct with thinking off are correct with it on; 95% exact "
              f"interval {_ci(f)}." + (f" Limit stops among them, not scored: {len(f['not_fixed_limit_stop'])}." if f["n"] else ""),
          f"Broken: {b['k']} of {b['n']} questions correct with thinking off are wrong, flagged or abstained with it on; "
          f"95% exact interval {_ci(b)}. Limit stops among them, not counted as broken: {len(b['limit_stop_not_counted'])}.",
          "", f"Limit stops (a reply stopped at the token limit, or a call refused by the context guard), listed apart: "
              f"{len(res['limit_stops'])}" + (f": {', '.join(res['limit_stops'])}" if res["limit_stops"] else "")]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--off", required=True, help="Gemma 4 31B thinking-off result file of wave 1a")
    ap.add_argument("--on", required=True, help="the thinking-on result file")
    ap.add_argument("--manifest", required=True, help="the manifest written by thinking_set")
    ap.add_argument("--out", help="write the full result as JSON to a new file")
    args = ap.parse_args(argv)
    if args.out and Path(args.out).exists():
        print(f"refused: {args.out} already exists; name a new file", file=sys.stderr)
        return 2
    try:
        res = compare(load_off(args.off), load_on(args.on), json.loads(Path(args.manifest).read_text()))
    except (InputError, OSError, KeyError, ValueError) as ex:
        print(f"refused: {ex}", file=sys.stderr)
        return 2
    print(render(res))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
