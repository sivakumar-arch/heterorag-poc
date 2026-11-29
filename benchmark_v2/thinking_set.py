"""
benchmark_v2/thinking_set.py
============================
The bounded question set of the conditional Gemma thinking-on run (Batch 116b; pre-registration v1.7, section 4,
condition 5; decisions of 2026-11-15 and 2026-11-29).

    python -m benchmark_v2.thinking_set --off data/w1a_gemma4_off.json --questions data/questions_w1a.jsonl \\
        --key data/sheets_w1a.key.json --form data/sheets_w1a_form_adjudicated.csv --out data/thinking_set.jsonl

The run is conditional: it happens only if Gemma 4 31B with thinking off made at least one adjudicated silent error on
a first-contact question. The trigger is mechanical. The script reads the adjudication record (the case-sheet key and
the classify form as filled in by the adjudicator) and refuses unless it holds such a case: a case of the Gemma
thinking-off file, on a first-contact question (strata FC-O or FC-A), that is neither an oracle error (the reader's
class, which rests on a reference query) nor removed by the ambiguity rule (``ambiguity.match``: the answer equals a
stored alternative reading). Nothing else excludes a case: the readers' class "ambiguous wording" is descriptive only
(v1.8 item 81) and does not remove a case (Batch 116c; the same rule as ``dev_pass``, which removes ambiguity matches
and listed oracle errors only). A class left empty for a case of that file refuses, because the record is then not
complete.

The set: every first-contact question Gemma did not answer correctly with thinking off, plus 30 of those it answered
correctly, drawn by ``random.Random(20261115).sample`` from their ids sorted first (all of them if there are fewer
than 30). Two SHA-256 hashes are recorded: of the sorted list of correct ids the draw was made from, and of the sorted
ids of the subset. The script refuses a file that is not Gemma 4 31B with thinking off and the checks off, or not
complete.

Writes the subset as a questions file (``--out``, a new file only) and a manifest beside it (``<out>.manifest.json``):
the ids, the counts, the seed, both hashes and the trigger cases.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

from benchmark_v2.ambiguity import match
from benchmark_v2.dev_pass import strata_of
from benchmark_v2.repeat_summary import group

SEED, N_CORRECT = 20261115, 30
GEMMA = "ollama:gemma4:31b"
ORACLE_ERROR = "oracle error"      # the only reader class that removes a case (section 6; Batch 116c)


class InputError(ValueError):
    pass


def sha256_ids(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def load_questions(path: str) -> dict[str, dict]:
    return {r["question_id"]: r for r in (json.loads(l) for l in Path(path).read_text().splitlines() if l.strip())}


def load_off(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text())
    meta, rows = data.get("meta", {}), data["rows"]
    bad = []
    for k in ("planner_model", "translator_model"):
        if meta.get(k) != GEMMA:
            bad.append(f"{k} = {meta.get(k)!r}")
    if str(meta.get("ollama_think")).lower() != "false":
        bad.append(f"ollama_think = {meta.get('ollama_think')!r} (thinking must be off)")
    if meta.get("semantic_checks"):
        bad.append("the semantic checks were on")
    if str(meta.get("reply_bonus", "0") or "0") != "0":
        bad.append(f"reply_bonus = {meta.get('reply_bonus')!r} (the thinking-off run keeps the registered limits)")
    if not meta.get("complete") or any(r.get("infra") for r in rows):
        bad.append("the run is not complete")
    if meta.get("thinking_off_leak"):      # Batch 117: the run is kept and reported, but cannot be the trigger source
        bad.append(f"thinking was set off but {meta.get('thinking_calls')} calls returned reasoning text (a leak)")
    if bad:
        raise InputError(f"{path} is not the complete Gemma 4 31B thinking-off run with the checks off: " + "; ".join(bad))
    return rows


def first_contact(rec: dict | None) -> bool:
    return rec is not None and "FC" in strata_of(rec)


def trigger_cases(key_path: str, form_path: str, off_path: str, questions: dict[str, dict],
                  off_rows: list[dict]) -> list[dict]:
    """The adjudicated silent cases of the Gemma thinking-off file on first-contact questions: not an oracle error
    by the reader's class, not removed by ``ambiguity.match`` on the thinking-off row."""
    by_q = {r["question_id"]: r for r in off_rows}
    key = json.loads(Path(key_path).read_text())
    with open(form_path, newline="") as fh:
        form = {r["case_id"]: r for r in csv.DictReader(fh)}
    off_name = Path(off_path).name
    found, empty = [], []
    for cid, k in key.items():
        if Path(str(k.get("file", ""))).name != off_name or k.get("system", "pipeline") != "pipeline":
            continue
        if not first_contact(questions.get(k["question_id"])):
            continue
        cls = (form.get(cid) or {}).get("class", "").strip()
        if not cls:
            empty.append(cid)
            continue
        if ORACLE_ERROR in cls.lower():
            continue
        row, rec = by_q.get(k["question_id"]), questions[k["question_id"]]
        if row is None:
            raise InputError(f"case {cid}: question {k['question_id']} is not in {off_name}")
        if match(row, rec) is not None:
            continue
        found.append({"case_id": cid, "question_id": k["question_id"], "class": cls})
    if empty:
        raise InputError(f"the adjudication record is not complete: no class for case(s) {', '.join(empty)} of {off_name}")
    if not found:
        raise InputError("the adjudication record holds no adjudicated silent case of Gemma with thinking off on a "
                         "first-contact question: the thinking-on run is not triggered")
    return found


def build_set(off_rows: list[dict], questions: dict[str, dict], seed: int = SEED, n_correct: int = N_CORRECT) -> dict:
    fc = [r for r in off_rows if first_contact(questions.get(r["question_id"]))]
    not_correct = sorted(r["question_id"] for r in fc if group(r["outcome"]) != "correct")
    correct = sorted(r["question_id"] for r in fc if group(r["outcome"]) == "correct")
    drawn = random.Random(seed).sample(correct, n_correct) if len(correct) > n_correct else list(correct)
    subset = sorted(not_correct + drawn)
    return {"seed": seed, "n_correct_target": n_correct, "first_contact": len(fc), "not_correct": not_correct,
            "correct_pool": len(correct), "correct_pool_sha256": sha256_ids(correct), "correct_drawn": sorted(drawn),
            "subset": subset, "subset_sha256": sha256_ids(subset)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--off", required=True, help="Gemma 4 31B thinking-off result file of wave 1a (checks off)")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--key", required=True, help="the case-sheet key of the adjudication (case_sheets .key.json)")
    ap.add_argument("--form", required=True, help="the classify form as filled in by the adjudicator (csv)")
    ap.add_argument("--out", required=True, help="the subset as a questions file (a new file)")
    args = ap.parse_args(argv)
    out, manifest = Path(args.out), Path(args.out + ".manifest.json")
    if out.exists() or manifest.exists():
        print(f"refused: {out if out.exists() else manifest} already exists; name a new file", file=sys.stderr)
        return 2
    try:
        questions = load_questions(args.questions)
        rows = load_off(args.off)
        trig = trigger_cases(args.key, args.form, args.off, questions, rows)
        s = build_set(rows, questions)
    except (InputError, OSError, KeyError, ValueError) as ex:
        print(f"refused: {ex}", file=sys.stderr)
        return 2
    out.write_text("".join(json.dumps(questions[q]) + "\n" for q in s["subset"]))
    manifest.write_text(json.dumps({**s, "off_file": args.off, "trigger_cases": trig}, indent=1))
    print(f"triggered by {len(trig)} adjudicated silent case(s): {', '.join(t['question_id'] for t in trig)}")
    print(f"first-contact questions {s['first_contact']}: not correct {len(s['not_correct'])}, correct {s['correct_pool']}; "
          f"drawn {len(s['correct_drawn'])} with random.Random({s['seed']}).sample from the sorted correct ids")
    print(f"sorted correct ids sha256 {s['correct_pool_sha256']}")
    print(f"subset ({len(s['subset'])} questions) sha256 {s['subset_sha256']}")
    print(f"written to {out} and {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
