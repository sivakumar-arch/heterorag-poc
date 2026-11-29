"""D05 substring audit (Siva's decision D3 of 2026-11-29, with Claude's five differences).

Template D05 asks for the questions with a tag whose title has a word; its gold is a whole-token match
(``Ctx.title_postings``: ``union.tokens``, lower case, no stemming). Its second wording says "whose title contains",
which also admits a substring reading. This script counts, for every system, the D05 outcomes that differ from
the gold only by such readings. It changes no gold, no wording and no result file, and decides nothing: the
stored alternative reading for D05 and D05E is Siva's decision, taken after these counts.

Readings, built from the oracle for each D05 or D05E record:
- token-substring gold: tagged with the tag, and a title token contains the word (the H3 definition, v1.8 item 79;
  what a wildcard query on the analysed title field returns). This is the proposed alternative reading;
- raw-substring gold: tagged, and the lower-cased title contains the word anywhere (Siva's first wording). Reported
  beside, with the number of records where the two differ.

For each D05 or D05E row that is not correct and not an abstention, every item of the answer that is not in the
gold is put in one class: ``prefix`` (a title token starts with the word), ``infix`` (a token contains it
elsewhere), ``raw only`` (the raw title contains it, no token does), ``inflection`` (no substring, but a token and
the word share the stem prefix, the first max(4, len - 3) letters, as the N1 title guard), ``not tagged`` (the item
does not carry the tag), ``other``. For a word of letters only, as every D05 word is (5 or more letters, alphabetic),
``raw only`` cannot occur: the tokenizer never splits a run of letters, so the two readings give the same set; the
count of records where they differ is reported as the check. The row then gets one verdict:
- ``equals token-substring gold``: the answer is that reading's gold exactly (ambiguity.match would remove it if
  the reading were stored);
- ``between gold and substring gold``: nothing of the gold is missing and every extra item is in the
  token-substring gold, but the answer is not equal to it (it stays silent under ambiguity.match: exact match only);
- ``inflection only``: nothing of the gold missing, every extra item is a substring or inflection match and at
  least one is an inflection (counted; not removed by the proposed reading);
- ``other``;
- ``not readable in full``: the file keeps only part of the answer (pipeline digests and rows keep the first 20
  items; an older agent transcript may have cut its final_answer call).

Answers: a pipeline row's ``answer_digest`` (complete when its size is at most the items it keeps); an agent row's
``answer_digest`` when it has one (Batch 114), otherwise the final_answer call read back from the transcript
(``agent_compare.recovered_result``). Outcomes: ``run_slice.classify`` for both systems (an agent row's
``outcome_classify``, or the read-back answer classified as the pipeline would).

Each result file is read with the questions file its own metadata names; a file whose metadata names none is
refused. The oracle is opened read-only. ``--out`` is never overwritten. Exit 0, or 2 on an input error.

    python -m benchmark_v2.substring_audit --oracle data/oracle_stats.sqlite --out data/d05_audit.json FILE...
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from benchmark_v2 import agent_baseline as ab
from benchmark_v2 import union
from benchmark_v2.agent_compare import recovered_result

TEMPLATES = ("D05", "D05E")
EXIT_INPUT = 2
VERDICTS = ("equals token-substring gold", "between gold and substring gold", "inflection only", "other",
            "not readable in full")


class InputError(ValueError):
    pass


def stem(x: str) -> str:
    return x[:max(4, len(x) - 3)]


class Oracle:
    """Titles (as tokens) and tag members, read once from the oracle."""

    def __init__(self, db):
        self.titles = {pid: (title or "") for pid, title in db.execute("SELECT post_id, title FROM v_question_docs")}
        self.tokens = {pid: union.tokens(t) for pid, t in self.titles.items()}
        self._db, self._tagged = db, {}

    def tagged(self, tag: str) -> set[int]:
        if tag not in self._tagged:
            self._tagged[tag] = {q for (q,) in self._db.execute("SELECT question_id FROM v_tagged WHERE tag = ?", (tag,))}
        return self._tagged[tag]

    def readings(self, tag: str, word: str) -> tuple[set[int], set[int]]:
        w, members = word.lower(), self.tagged(tag)
        tok = {q for q in members if any(w in t for t in self.tokens.get(q, ()))}
        raw = {q for q in members if w in self.titles.get(q, "").lower()}
        return tok, raw

    def item_class(self, q, tag: str, word: str) -> str:
        w = word.lower()
        if q not in self.tagged(tag):
            return "not tagged"
        toks = self.tokens.get(q, [])
        if any(t.startswith(w) for t in toks):
            return "prefix"
        if any(w in t for t in toks):
            return "infix"
        if w in self.titles.get(q, "").lower():
            return "raw only"
        if any(len(t) >= 4 and (t.startswith(stem(w)) or w.startswith(stem(t))) for t in toks):
            return "inflection"
        return "other"


def as_int(x):
    v = ab.canonical(x)
    return v


def answer_of(row: dict, rec: dict) -> tuple[str | None, list | None]:
    """(classify outcome, the answer's items or None when the file does not keep them all)."""
    agent = "arm" in row and "plan" not in row
    if agent and "outcome_classify" not in row:
        res = recovered_result(row)
        if res is None:
            return row.get("outcome"), None
        outcome = ab.classify_as_pipeline(rec, res)
        if outcome.startswith("abstain") or not res.answered:
            return outcome, []
        return outcome, sorted({json.dumps(as_int(v)): as_int(v) for v in res.values}.values(), key=str)
    outcome = row.get("outcome_classify") if agent else row.get("outcome")
    dg = row.get("answer_digest") or {}
    if dg.get("type") == "abstain" or str(outcome).startswith("abstain"):
        return outcome, []
    head = dg.get("head")
    if head is None or dg.get("size", 0) > len(head):
        return outcome, None
    return outcome, [as_int(v) for v in head]


def audit_row(row: dict, rec: dict, oracle: Oracle) -> dict | None:
    outcome, items = answer_of(row, rec)
    if outcome == "correct" or str(outcome).startswith("abstain"):
        return None
    tag, word = rec["params"]["tag"], rec["params"]["word"]
    out = {"question_id": rec["question_id"], "template": rec["template"], "outcome": outcome, "word": word}
    if items is None:
        return {**out, "verdict": "not readable in full"}
    gold = {as_int(v) for v in rec["gold"]}
    tok, _ = oracle.readings(tag, word)
    got = set(items)
    extra, missing = sorted(got - gold, key=str), sorted(gold - got, key=str)
    classes = Counter(oracle.item_class(q, tag, word) for q in extra)
    substringish = {"prefix", "infix"}
    if got == tok and got != gold:
        verdict = "equals token-substring gold"
    elif not missing and extra and set(classes) <= substringish:
        verdict = "between gold and substring gold"
    elif not missing and extra and set(classes) <= substringish | {"inflection"} and classes["inflection"]:
        verdict = "inflection only"
    else:
        verdict = "other"
    return {**out, "verdict": verdict, "extra": len(extra), "missing": len(missing), "extra_classes": dict(classes),
            "token_substring_gold_size": len(tok), "gold_size": len(gold)}


def load(path: str) -> tuple[dict, list[dict]]:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or "rows" not in data:
        raise InputError(f"{path} is not a result file (no rows)")
    meta = data.get("meta") or {}
    if not meta.get("questions_file"):
        raise InputError(f"{path}: the run metadata names no questions file")
    return meta, data["rows"]


def load_questions(path: str) -> dict[str, dict]:
    p = Path(path)
    if not p.exists():
        raise InputError(f"questions file {path} (named in the run metadata) not found")
    return {r["question_id"]: r for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip())}


def system_of(meta: dict) -> str:
    """Model and arm, with the bind policy and the local sampling when the metadata records them, so that runs that
    differ in either are never pooled."""
    model = meta.get("planner_model") or meta.get("model") or "?"
    name = f"{model} agent {meta['arm']}" if meta.get("arm") else f"{model} pipeline"
    if meta.get("translator_model") and meta.get("translator_model") != model:
        name += f" (translator {meta['translator_model']})"
    extras = [f"{k} {meta[k]}" for k in ("bind_policy", "ollama_sampling", "ollama_think") if meta.get(k)]
    return name + (f" [{', '.join(extras)}]" if extras else "")


def audit(files: list[str], oracle: Oracle) -> dict:
    per_file, definitions = {}, Counter()
    seen_records: set[tuple[str, str]] = set()
    for f in files:
        meta, rows = load(f)
        qs = load_questions(meta["questions_file"])
        res = {"system": system_of(meta), "questions_file": meta["questions_file"], "rows": 0, "correct": 0,
               "abstained": 0, "audited": [], "verdicts": Counter()}
        for row in rows:
            rec = qs.get(row.get("question_id"))
            if rec is None or rec.get("template") not in TEMPLATES:
                continue
            key = (meta["questions_file"], rec["question_id"])
            if key not in seen_records:
                seen_records.add(key)
                tok, raw = oracle.readings(rec["params"]["tag"], rec["params"]["word"])
                definitions["records"] += 1
                definitions["token and raw readings differ"] += tok != raw
                definitions["token reading differs from gold"] += tok != {as_int(v) for v in rec["gold"]}
            res["rows"] += 1
            a = audit_row(row, rec, oracle)
            if a is None:
                outcome, _ = answer_of(row, rec)
                res["correct" if outcome == "correct" else "abstained"] += 1
                continue
            res["audited"].append(a)
            res["verdicts"][a["verdict"]] += 1
        res["verdicts"] = {v: res["verdicts"][v] for v in VERDICTS}
        per_file[f] = res
    by_system: dict[str, Counter] = {}
    for r in per_file.values():
        c = by_system.setdefault(r["system"], Counter())
        c["rows"] += r["rows"]
        c["not correct"] += len(r["audited"])
        for v, n in r["verdicts"].items():
            c[v] += n
    return {"templates": list(TEMPLATES), "definitions": dict(definitions),
            "by_system": {k: dict(v) for k, v in by_system.items()}, "files": per_file}


def render(res: dict) -> str:
    d = res["definitions"]
    lines = [f"D05 and D05E records read: {d.get('records', 0)}; token and raw readings differ on "
             f"{d.get('token and raw readings differ', 0)}; token reading differs from the gold on "
             f"{d.get('token reading differs from gold', 0)}", "",
             "system | rows | not correct | " + " | ".join(VERDICTS)]
    for s, c in sorted(res["by_system"].items()):
        lines.append(f"{s} | {c.get('rows', 0)} | {c.get('not correct', 0)} | " + " | ".join(str(c.get(v, 0)) for v in VERDICTS))
    lines.append("\ndescriptive; no gold or wording changed")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        if Path(args.out).exists():
            raise InputError(f"{args.out} exists; it is never overwritten")
        res = audit(args.files, Oracle(union.open_union(args.oracle)))
    except InputError as ex:
        print(f"refused: {ex}", file=sys.stderr)
        return EXIT_INPUT
    Path(args.out).write_text(json.dumps(res, indent=2, default=str))
    print(render(res))
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
