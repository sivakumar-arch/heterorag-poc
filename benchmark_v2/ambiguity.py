"""Ambiguity cases by exact match with stored alternative golds, and the H2 report (Batch 110; v1.8 items 74, 75, 78
to 81).

A silent case (``replay_checks.outcome_class``: outcome ``wrong`` or ``partial_violated``) leaves the silent set as an
ambiguity case only if its answer equals exactly one of the alternative golds stored in its question record at
generation, and only an alternative that differs from the main gold can match (``alt_differs``). No reader judgment
enters: the readers' class "other: ambiguous wording" is descriptive only and is never read here. Shapes whose
records carry no alternative gold (S1, S2, H4, N1, the REPEAT shapes) have no ambiguity class.

Matching:
- a set answer (H2, H3): same answer type, size and SHA-1 as ``run_slice.answer_digest`` computes for the run's
  answer, computed here with the same function on the alternative set;
- a count answer (H1): never on the number. The alternative's set of counted questions is matched against the set
  the pipeline counted, the output of the step feeding the count step of the plan that ran, by size and the
  step record's ``value_hash`` (``questions.id_hash``). A count equal to an alternative count with another set
  stays silent. A plan with no count step, or whose counted step has no recorded set, cannot match.

The H2 report (descriptive): outcomes by wording variant (``questions.variant_of``), and the answers with exactly
one item where the gold has more than one, by variant (the "any" reading of wording 3, recorded with no gold).

Records of generator 2.5 or earlier are read too: H2's ``gold_exclusive`` is read as the exclusive alternative
(``questions.alt_golds``). Read-only; writes one JSON report. Exit 0, or 2 on an input error.

    python -m benchmark_v2.ambiguity RESULT_FILES --questions QUESTIONS.jsonl --out data/ambiguity.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from benchmark_v2.dev_pass import _plan
from benchmark_v2.fa_tally import repeated_files
from benchmark_v2.questions import alt_differs, alt_golds, id_hash, variant_of
from benchmark_v2.replay_checks import outcome_class
from benchmark_v2.run_slice import answer_digest
from heterorag.federation import Op
from heterorag.federation.answer import Answer

EXIT_INPUT = 2


def _set_digest(ids) -> dict:
    d = answer_digest(Answer("ids", sorted(ids)))
    return {"type": d["type"], "size": d["size"], "sha1": d["sha1"]}


def counted_set(row: dict) -> tuple[int, str] | None:
    """(size, value_hash) of the set the pipeline counted: the input of the count step of the plan that ran."""
    plan = _plan(row)
    if plan is None:
        return None
    counts = [s for s in plan.steps if s.op is Op.COUNT]
    if len(counts) != 1 or len(counts[0].inputs) != 1:
        return None
    rec = {r.get("step"): r for r in row.get("step_records") or []}.get(counts[0].inputs[0])
    if not rec or rec.get("value_size") is None or not rec.get("value_hash"):
        return None
    return int(rec["value_size"]), rec["value_hash"]


def match(row: dict, rec: dict) -> str | None:
    """The name of the stored alternative gold the row's answer equals exactly, or None."""
    golds, differs = alt_golds(rec), alt_differs(rec)
    names = [k for k in sorted(golds) if differs.get(k)]
    if not names:
        return None
    if rec.get("answer_type") == "scalar":
        got = counted_set(row)
        if got is None:
            return None
        for k in names:
            g = golds[k]
            if isinstance(g, dict) and "set" in g and (len(g["set"]), id_hash(g["set"])) == got:
                return k
        return None
    dg = row.get("answer_digest") or {}
    if dg.get("type") != "ids":
        return None
    for k in names:
        alt = _set_digest(golds[k])
        if (dg.get("size"), dg.get("sha1")) == (alt["size"], alt["sha1"]):
            return k
    return None


def analyse(rows: list[dict], questions: dict[str, dict]) -> dict:
    per_shape: dict[str, Counter] = defaultdict(Counter)
    cases: list[dict] = []
    h2_outcomes: dict[str, Counter] = defaultdict(Counter)
    h2_one_item: Counter = Counter()
    for row in rows:
        rec = questions[row["question_id"]]
        shape, cls = rec.get("template", "?"), outcome_class(row)
        if shape == "H2":
            v = str(variant_of(rec))
            h2_outcomes[v][cls] += 1
            dg = row.get("answer_digest") or {}
            if dg.get("type") == "ids" and dg.get("size") == 1 and len(rec.get("gold") or []) > 1:
                h2_one_item[v] += 1
        if cls != "silent":
            continue
        per_shape[shape]["silent"] += 1
        hit = match(row, rec)
        if hit is None:
            per_shape[shape]["still silent"] += 1
        else:
            per_shape[shape][f"ambiguity: {hit}"] += 1
            cases.append({"question_id": row["question_id"], "shape": shape, "reading": hit})
    return {"per_shape": {k: dict(sorted(v.items())) for k, v in sorted(per_shape.items())}, "ambiguity": cases,
            "h2_by_variant": {k: dict(sorted(v.items())) for k, v in sorted(h2_outcomes.items())},
            "h2_one_item_answers_by_variant": dict(sorted(h2_one_item.items()))}


def load_questions(path: str) -> dict[str, dict]:
    return {r["question_id"]: r for r in (json.loads(x) for x in Path(path).read_text().splitlines() if x.strip())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", help="result files (JSON with meta and rows)")
    ap.add_argument("--questions", required=True, help="the question file the runs used")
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
    report: dict = {"questions": args.questions, "files": {}}
    for f, d in data.items():
        rows = d.get("rows") or []
        missing = sorted({r.get("question_id") for r in rows} - set(questions))
        if missing:
            print(f"{f}: {len(missing)} question ids not in {args.questions} (first: {missing[0]})", file=sys.stderr)
            return EXIT_INPUT
        res = analyse(rows, questions)
        report["files"][f] = res
        print(f"{f}:")
        for shape, c in res["per_shape"].items():
            print(f"    {shape:5s} " + ", ".join(f"{k} {v}" for k, v in c.items()))
        if res["h2_by_variant"]:
            print("    H2 by wording variant: " + "; ".join(
                f"variant {v}: " + ", ".join(f"{k} {n}" for k, n in c.items()) for v, c in res["h2_by_variant"].items()))
            print(f"    H2 answers with one item where the gold has more, by variant: "
                  f"{res['h2_one_item_answers_by_variant'] or 'none'}")
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"report written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
