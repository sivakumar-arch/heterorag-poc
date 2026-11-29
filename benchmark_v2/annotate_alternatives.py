"""Write an annotated copy of a questions file with the stored alternative readings added (Batch 120).

Questions files made before generator 2.7 carry no D05 or D05E alternative. Decision of 2026-11-29: the substring
reading ("whose title contains") is stored on every D05 and D05E record, as for H3, so that ``ambiguity.match``
treats an answer equal to it as an ambiguity case and not a silent error. This script adds that reading to an
existing file without regenerating it: each D05 and D05E record gains ``alt_golds["substring"]`` and
``alt_differs["substring"]``, computed from the oracle exactly as the generator computes them
(``catalogue_d.d05_alternatives``), and ``alt_source`` naming this batch. Nothing else in any record changes:
question id, text, paraphrases, parameters, plan, gold, stratum, variant and the ``oracle`` fingerprint are copied
as they are, and records of other templates are copied unchanged. A record that already has a substring reading
keeps it.

Which file each script reads (the run files never change):
- the runs (``run_slice``, ``agent_baseline``) read the questions file they are given, so a result file's
  ``questions_file`` keeps naming the original file;
- the analyses that apply the ambiguity rule (``dev_pass``, ``agent_compare``, ``thinking_set`` and the
  ``ambiguity`` report) read the file given with ``--questions``; for the dev files that is the annotated copy,
  for wave 1a the generated file (generator 2.7 writes the reading itself, so no copy is needed). ``case_sheets``
  reads ``--questions`` too but does not apply the rule (every silent case gets a sheet; the rule is applied
  after adjudication), so either file gives the same sheets;
- ``substring_audit`` reads the file a result file's metadata names and computes the readings from the oracle.
The copy carries the same ``oracle`` fingerprint as the original, so tools that refuse mixed fingerprints
(``oracle_sample``, ``pool_counts``, ``validate_instances``) accept either file and both together.

Refusals: an existing ``--out``; ``--out`` equal to the input; a record made from another oracle (its fingerprint
differs from the oracle given). The oracle is opened read-only. Exit 0, or 2 on an input error.

    python -m benchmark_v2.annotate_alternatives --oracle data/oracle_stats.sqlite \\
        --questions data/questions_v2_dev_classD_cp1b.final.jsonl --out data/questions_v2_dev_classD_cp1b.final.alt.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from benchmark_v2 import union
from benchmark_v2.catalogue_d import d05_alternatives
from benchmark_v2.questions import Ctx, oracle_fingerprint

EXIT_INPUT = 2
SOURCE = "annotate_alternatives (Batch 120)"
ANNOTATE = {"D05": d05_alternatives, "D05E": d05_alternatives}


class InputError(ValueError):
    pass


def annotate(records: list[dict], ctx: Ctx, fingerprint: str) -> tuple[list[dict], dict]:
    out, counts = [], {"records": len(records), "annotated": 0, "kept": 0, "differs": 0}
    other = sorted({str(r.get("oracle")) for r in records if r.get("oracle") not in (None, fingerprint)})
    if other:
        raise InputError(f"records made from another oracle (fingerprints {other}); this oracle is {fingerprint}")
    for rec in records:
        fn = ANNOTATE.get(rec.get("template"))
        if fn is None:
            out.append(rec)
            continue
        if "substring" in (rec.get("alt_golds") or {}):
            counts["kept"] += 1
            out.append(rec)
            continue
        extra = fn(ctx, rec["params"], set(rec["gold"]))
        new = dict(rec)
        new["alt_golds"] = {**(rec.get("alt_golds") or {}), **extra["alt_golds"]}
        new["alt_differs"] = {**(rec.get("alt_differs") or {}), **extra["alt_differs"]}
        new["alt_source"] = SOURCE
        counts["annotated"] += 1
        counts["differs"] += bool(extra["alt_differs"]["substring"])
        out.append(new)
    return out, counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        if Path(args.out).resolve() == Path(args.questions).resolve():
            raise InputError("--out must not be the input file")
        if Path(args.out).exists():
            raise InputError(f"{args.out} exists; it is never overwritten")
        records = [json.loads(x) for x in Path(args.questions).read_text().splitlines() if x.strip()]
        db = union.open_union(args.oracle)
        new, counts = annotate(records, Ctx(db, 1), oracle_fingerprint(db))
    except InputError as ex:
        print(f"refused: {ex}", file=sys.stderr)
        return EXIT_INPUT
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in new))
    print(f"{counts['records']} records read; {counts['annotated']} D05 or D05E records annotated "
          f"({counts['differs']} with a substring reading that differs from the gold); {counts['kept']} already had "
          f"one; every other field unchanged. Written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
