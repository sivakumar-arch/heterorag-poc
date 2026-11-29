"""Check that the wording variant read from question records agrees with the one formerly derived from the question
id (Batch 110).

From Batch 110 the record is the single source of the wording variant (``questions.variant_of``: the ``variant``
field, or the index of the record's text among its paraphrases for records made before generator 2.6). Before it,
``pattern_key`` derived the variant from the question id as (n - 1) mod 3, or from ``params["variant"]`` for H4.
This script lists, per question file, how many records agree and every record where the two differ or the record
gives no variant. Read-only. Exit 0 if all agree, 1 if any record differs or has no variant, 2 on an input error.

    python -m benchmark_v2.variant_check data/questions_v2_dev_classD_cp1b.final.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from benchmark_v2.questions import variant_of


def id_variant(rec: dict) -> int | None:
    """The former derivation (pattern_key before Batch 110)."""
    params = rec.get("params") or {}
    if "variant" in params:
        return int(params["variant"])
    try:
        return (int(str(rec["question_id"]).rsplit("-", 1)[1]) - 1) % 3
    except (KeyError, ValueError, IndexError):
        return None


def check(records: list[dict]) -> tuple[int, list[tuple[str, int | None, int | None]]]:
    agree, differ = 0, []
    for r in records:
        a, b = id_variant(r), variant_of(r)
        if a is not None and a == b:
            agree += 1
        else:
            differ.append((r.get("question_id"), a, b))
    return agree, differ


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", help="question files (JSON lines)")
    args = ap.parse_args(argv)
    bad = False
    for f in args.files:
        try:
            records = [json.loads(x) for x in Path(f).read_text().splitlines() if x.strip()]
        except (OSError, ValueError) as ex:
            print(f"cannot read {f} ({type(ex).__name__}: {ex})", file=sys.stderr)
            return 2
        agree, differ = check(records)
        print(f"{f}: {len(records)} records, {agree} agree, {len(differ)} differ or give no variant")
        for qid, a, b in differ:
            print(f"    {qid}: from the id {a}, from the record {b}")
        bad = bad or bool(differ)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
