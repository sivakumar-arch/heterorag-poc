"""Re-score of recorded dev rows after the null fix in the executor (Batch 109; decision of 2026-11-28).

The executor now drops null identifiers from set steps and counts them per step (``nulls_dropped``). This script
measures what that changes on saved result files. For every row whose plan ran (``executed_plan``, else ``plan``)
and whose retrieve steps all have a recorded final query, the plan is executed again with those queries on the live
stores, through the current executor, with the run's cap and the run's semantic-checks setting; no model is called.
The new answer is scored against the gold of the question file, and the containment counter of the steps in the C5
scope (``dev_pass.in_scope``) is summed. Every row whose outcome or C5 count differs from the recorded one is listed
with its steps, the nulls dropped and the recorded and new counters.

A change on a row where no null was dropped is not caused by the fix: it means the replay does not reproduce the run
(for example a store answering differently, or a pipeline step outside the executor). Such rows are listed apart, so
the effect of the fix is not confused with replay error.

Rows that cannot be replayed are counted by reason: no plan or no step records (the run stopped before execution), a
retrieve step without a recorded query, or a crash. A crash row records no plan or query, so its outcome under the
fix needs the question run again; crash rows whose reason shows a null in a sort (``NoneType``) are listed by name.

Read-only on the stores, the result files and the question file; writes one JSON report. A question record of the
test split stops the script before any store is touched. Exit status 0 if no row changes, 1 if any row changes, 2 on
an input error.

    python -m benchmark_v2.null_replay data/t0_qwen_cost_1.json data/t0_gptoss_cost_1.json \\
        data/t0_mistral_cost_1.json data/t0_gemma4_cost_1.json \\
        --questions data/questions_v2_dev_classD_cp1b.final.jsonl --out data/null_replay_t0.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from benchmark_v2.dev_pass import _plan, _with_origins, bind_origins, in_scope
from benchmark_v2.fa_tally import attribution, repeated_files
from benchmark_v2.run_slice import CAP, classify
from heterorag.federation import Executor, Op

EXIT_CHANGED = 1
EXIT_INPUT = 2


def _c5(plan, step_rows: dict[str, dict]) -> int:
    """Sum of the containment counter over the steps in the C5 scope."""
    scoped = {s.id for s in plan.steps if s.bind is not None and in_scope(s)}
    return sum(int(step_rows[s].get("outside_bound") or 0) for s in scoped if s in step_rows)


def replay_row(row: dict, rec: dict, clients: dict, cap: int) -> dict:
    """One row: {"status": "replayed" | reason, ...}. Replayed rows carry the recorded and new outcome and C5 count,
    and per step the nulls dropped and the recorded and new counters."""
    reason = str(row.get("reason") or "")
    if reason.startswith("crash:"):
        return {"status": "crash", "null_in_sort": "NoneType" in reason, "reason": reason[:240]}
    plan = _plan(row)
    if plan is None or not row.get("step_records"):
        return {"status": "not executed"}
    plan = _with_origins(plan, bind_origins(row))
    queries = row.get("queries") or {}
    if any(not str(queries.get(s.id) or "").strip() for s in plan.steps if s.op is Op.RETRIEVE):
        return {"status": "step without a query"}
    executor = Executor(clients, cap=cap, containment=bool(row.get("semantic_checks")))
    try:
        run = executor.run(plan, queries)
    except Exception as ex:                                  # a store error or an invalid plan: reported, not hidden
        return {"status": "replay error", "reason": f"{type(ex).__name__}: {ex}"[:240]}
    old_steps = {r["step"]: r for r in row["step_records"]}
    new_steps = {sid: r.to_dict() for sid, r in run.records.items()}
    steps = []
    for sid, new in new_steps.items():
        old = old_steps.get(sid, {})
        steps.append({"step": sid, "nulls_dropped": new["nulls_dropped"],
                      "outside_bound": [old.get("outside_bound"), new["outside_bound"]],
                      "value_size": [old.get("value_size"), new["value_size"]]})
    return {"status": "replayed", "outcome": [row.get("outcome"), classify(run.answer, rec)],
            "c5": [_c5(plan, old_steps), _c5(plan, new_steps)],
            "nulls_dropped": sum(s["nulls_dropped"] for s in steps), "steps": steps}


def replay_file(rows: list[dict], questions: dict[str, dict], clients: dict, cap: int) -> dict:
    out = {"status": Counter(), "rows_with_nulls": 0, "changed": [], "changed_without_null": [], "crash_null": []}
    for row in rows:
        qid = row.get("question_id")
        res = replay_row(row, questions[qid], clients, cap)
        out["status"][res["status"]] += 1
        if res["status"] == "crash" and res["null_in_sort"]:
            out["crash_null"].append({"question_id": qid, "reason": res["reason"]})
        if res["status"] != "replayed":
            continue
        if res["nulls_dropped"]:
            out["rows_with_nulls"] += 1
        if res["outcome"][0] != res["outcome"][1] or res["c5"][0] != res["c5"][1]:
            entry = {"question_id": qid, "outcome": res["outcome"], "c5": res["c5"],
                     "nulls_dropped": res["nulls_dropped"],
                     "steps": [s for s in res["steps"] if s["nulls_dropped"] or s["outside_bound"][0] != s["outside_bound"][1]
                               or s["value_size"][0] != s["value_size"][1]]}
            (out["changed"] if res["nulls_dropped"] else out["changed_without_null"]).append(entry)
    return out


def load_questions(path: str) -> dict[str, dict]:
    recs = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("split") == "test":
                raise ValueError(f"{path} holds a test-split record ({r.get('question_id')}); refused")
            recs[r["question_id"]] = r
    return recs


def main(argv: list[str] | None = None, clients: dict | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", help="result files (JSON with meta and rows)")
    ap.add_argument("--questions", required=True, help="question file the runs used (dev split only)")
    ap.add_argument("--out", required=True, help="JSON report")
    args = ap.parse_args(argv)
    repeats = repeated_files(args.files)
    if repeats:
        for m in repeats:
            print(f"refused, a file is given twice: {m}", file=sys.stderr)
        return EXIT_INPUT
    try:
        questions = load_questions(args.questions)
        data = {f: json.loads(Path(f).read_text()) for f in args.files}
    except (OSError, ValueError, KeyError) as ex:
        print(f"cannot read the inputs ({type(ex).__name__}: {ex})", file=sys.stderr)
        return EXIT_INPUT
    for f, d in data.items():
        missing = sorted({r.get("question_id") for r in d.get("rows") or []} - set(questions))
        if missing:
            print(f"{f}: {len(missing)} question ids not in {args.questions} (first: {missing[0]})", file=sys.stderr)
            return EXIT_INPUT
    if clients is None:
        from heterorag.federation.clients import live_clients
        clients = live_clients()
    report: dict = {"questions": args.questions, "files": {}}
    any_change = False
    for f, d in data.items():
        meta = d.get("meta") or {}
        group, model = attribution(meta)
        cap = int(meta.get("cap") or CAP)
        res = replay_file(d.get("rows") or [], questions, clients, cap)
        res["status"] = dict(sorted(res["status"].items()))
        report["files"][f] = {"group": group, "model": model, "cap": cap, **res}
        any_change = any_change or bool(res["changed"] or res["changed_without_null"])
        print(f"{f}: {model or '?'} ({group}), cap {cap}")
        print(f"    rows {res['status']}; replayed rows with a null dropped: {res['rows_with_nulls']}")
        print(f"    changed by the fix: {len(res['changed'])}; changed with no null dropped (replay difference): "
              f"{len(res['changed_without_null'])}; crash rows with a null in a sort: {len(res['crash_null'])}")
        for label, items in (("changed", res["changed"]), ("no null", res["changed_without_null"])):
            for x in items:
                steps = "; ".join(f"{s['step']} nulls {s['nulls_dropped']} outside {s['outside_bound'][0]}->"
                                  f"{s['outside_bound'][1]} size {s['value_size'][0]}->{s['value_size'][1]}"
                                  for s in x["steps"])
                print(f"    {label:8s} {x['question_id']:12s} outcome {x['outcome'][0]} -> {x['outcome'][1]}; "
                      f"C5 {x['c5'][0]} -> {x['c5'][1]}; {steps}")
        for x in res["crash_null"]:
            print(f"    crash    {x['question_id']:12s} {x['reason'][:160]}")
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"report written to {args.out}")
    return EXIT_CHANGED if any_change else 0


if __name__ == "__main__":
    sys.exit(main())
