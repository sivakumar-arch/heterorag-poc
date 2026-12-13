"""Reading sheet for the outside reading check (build item 13 of the pre-registration v1.8, Batch 125).

Turns question records (the oracle sample of the fresh set, ``oracle_sample --out``) into a sheet a reader can judge:
one static HTML page (no scripts, no external resources, printable from the browser) and a CSV answer form with the
columns of the reader's instructions (``claude/HeteroRAG_Reader1_Instructions_H1_H4_Checks.md``).

For every question: its label (the question id), the question as worded, and the correct answer (the gold of the
record) with the raw facts from the oracle that bear on it:
  H1  the count; the number of users who hold the badge; every counted question with its title, creation date, the
      user who asked it and that user's first award date of the badge (the counted set is recomputed with the
      generator's own functions and must equal the recorded count, or the sheet is refused)
  H2  every question: title, tags, whether it has an accepted answer
  H3  every user: display name, reputation, and the user's earliest answer containing the word (by the gold's
      tokenizer) whose plain text shows the word, with its date and an extract of about 30 words around the word;
      if the word is only in markup or code in every such answer, the earliest one's raw text around the word,
      tags visible, the word marked and the fact said
  H4  every user: display name, up-votes cast, and the user's earliest question created in the year, title and date
  other shapes (``--shapes``): the gold item by item, labelled (users by name and reputation, questions by title,
      score and date, tags and badges by name), a number, or "empty"
No output of the system under test is read: the script takes question files and the oracle only.

Default shapes: H1 to H4 (the probe template H4P counts as H4). ``--shapes`` takes template ids and the groups H,
FC (H1 to H4, S1, S2), N1 (D01E, D05E), REPEAT (D01, D05, D07, D04) and ALL. ``--ids`` builds a sheet of the named
questions only (a second sheet with replacements). A sheet built from questions whose ids lack the fresh prefix
``F-`` carries the line "DRY RUN: not the registered questions".

Batch E1 (extension pre-registration v0.2, section 2a): the community named in the sheet's text and the fresh prefix
are the community profile's (``benchmark_v2.community``; ``--community``, default the active profile, ``stats``:
"stats" and ``F-``). An oracle registered for another profile is refused (``community.oracle_problem``).

Refused (nothing written): an existing output, an output named like a dev question file or a test file, a
test-split record, a record made on another oracle (fingerprint), no question selected, a recomputed H1 count that
differs from the record.

    python -m benchmark_v2.reading_sheet --questions data/oracle_sample_fresh.jsonl --oracle data/oracle_stats.sqlite \\
        --out data/reading_sheet_reader1.html
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
from datetime import date
from pathlib import Path

from benchmark_v2 import catalogue_d, catalogue_fc, community, questions, union
from benchmark_v2.catalogue_n1 import clean_body

ORDER = ("H1", "H2", "H3", "H4", "S1", "S2", "D01E", "D05E", "D01", "D05", "D07", "D04")
GROUPS = {"H": ("H1", "H2", "H3", "H4"), "FC": ("H1", "H2", "H3", "H4", "S1", "S2"), "N1": ("D01E", "D05E"),
          "REPEAT": ("D01", "D05", "D07", "D04"), "ALL": ORDER}
SHAPE_OF = {"H4P": "H4"}
CSV_COLUMNS = ("Label", "A: another reading?", "B: answer looks right?", "Confidence (1 to 5)", "Note")
# Batch E1: these names hold the active community profile's values (``community.use``), ``stats`` by default.
FRESH_PREFIX = community.STATS.id_prefix
COMMUNITY = community.STATS.name
EXTRACT_WORDS = 15                                       # words on each side of the word in an H3 extract
READINGS = {                                             # as in the reader's instructions, section 3
    "H1": "A holder is any user who holds the badge in the copy, whenever it was awarded; the answer counts that "
          "user's questions created in the given year.",
    "H2": "The question carries the tag, and it has the word in its title, or an accepted answer, or both.",
    "H3": "Reputation less than the number (not equal), and at least one answer containing the word as a separate "
          "word; capital letters do not matter; other forms of the word and the word inside a longer word do not "
          "count; a word joined by a hyphen counts.",
    "H4": "The user asked at least one question created in the given year, and the total up-votes the user has cast "
          "over the whole account is at least the number (a total equal to the number counts).",
}


class Refused(Exception):
    """A precondition is not met; nothing is written."""


def shape(rec: dict) -> str:
    return SHAPE_OF.get(rec["template"], rec["template"])


def expand_shapes(spec: str | None) -> tuple[str, ...]:
    if not spec:
        return GROUPS["H"]
    out: list[str] = []
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        names = GROUPS.get(part.upper(), (part,))
        for n in names:
            if n not in ORDER:
                raise Refused(f"unknown shape {n!r}; known: {', '.join(ORDER)} and the groups {', '.join(GROUPS)}")
            if n not in out:
                out.append(n)
    return tuple(out)


# ----------------------------------------------------------------------------- facts from the oracle

def _one(db, sql: str, args=()):
    return db.execute(sql, args).fetchone()


def _user(db, uid) -> tuple[str, int | None, int | None]:
    r = _one(db, "SELECT display_name, reputation, up_votes FROM users WHERE id = ?", (uid,))
    return ((r[0] or "(no name)"), r[1], r[2]) if r else (f"(user {uid} not in the data)", None, None)


def _question(db, qid) -> tuple[str, str, int | None, int | None]:
    r = _one(db, "SELECT title, creation_date, score, accepted_answer_id FROM posts WHERE id = ?", (qid,))
    return ((r[0] or "(no title)"), (r[1] or "")[:10], r[2], r[3]) if r else (f"(question {qid} not in the data)", "", None, None)


def _tags(db, qid) -> str:
    return ", ".join(t for (t,) in db.execute("SELECT tag FROM post_tags WHERE post_id = ? ORDER BY tag", (qid,)))


def extract(body: str, word: str, n: int = EXTRACT_WORDS) -> tuple[str, bool]:
    """(about 2n + 1 words around the first whole-word match of ``word`` in the cleaned text, found in the text).
    If the word is only in markup or code that cleaning removes, the start of the raw text is given and False."""
    text = " ".join(html.unescape(clean_body(body)).split())
    m = re.search(r"(?<![0-9A-Za-z_])" + re.escape(word) + r"(?![0-9A-Za-z_])", text, re.I)
    if not m:
        raw = " ".join(html.unescape(body or "").split())
        return " ".join(raw.split()[: 2 * n + 1]), False
    # the text has single spaces; the pieces next to the word keep their spacing (a hyphen-joined word stays joined)
    before, after = text[: m.start()].split(" "), text[m.end():].split(" ")
    pre, post = " ".join(before[-(n + 1):]), " ".join(after[: n + 1])
    return (pre + "⟦" + m.group(0) + "⟧" + post).strip(), True


def extract_raw(body: str, word: str, n: int = EXTRACT_WORDS) -> str:
    """About 2n + 1 words of the raw stored text (entities decoded, tags kept) around the first whole-word match of
    ``word``, the word marked; the start of the raw text if no whole-word match is found there."""
    text = " ".join(html.unescape(body or "").split())
    m = re.search(r"(?<![0-9A-Za-z_])" + re.escape(word) + r"(?![0-9A-Za-z_])", text, re.I)
    if not m:
        return " ".join(text.split()[: 2 * n + 1])
    before, after = text[: m.start()].split(" "), text[m.end():].split(" ")
    pre, post = " ".join(before[-(n + 1):]), " ".join(after[: n + 1])
    return (pre + "\u27e6" + m.group(0) + "\u27e7" + post).strip()


def facts(c: questions.Ctx, rec: dict) -> tuple[list[str], list[str], list[list[str]]]:
    """(summary lines, column names, rows) for one question."""
    db, p, s, gold = c.db, rec.get("params") or {}, shape(rec), rec.get("gold")
    if s == "H1":
        counted = catalogue_fc._h1_questions(c, p["badge"]) & catalogue_fc._questions_of_year(c).get(p["year"], set())
        if len(counted) != gold:
            raise Refused(f"{rec['question_id']}: recomputed H1 count {len(counted)} differs from the record's {gold}")
        holders = catalogue_d._badge_holders(c).get(p["badge"], set())
        asker = catalogue_d._asker_of(c)
        rows = []
        for q in sorted(counted, key=lambda q: (_question(db, q)[1], q)):
            title, created, _, _ = _question(db, q)
            u = asker.get(q)
            first = _one(db, "SELECT MIN(date) FROM badges WHERE name = ? AND user_id = ?", (p["badge"], u))
            rows.append([title, created, _user(db, u)[0], (first[0] or "")[:10] if first else ""])
        return ([f"Correct answer: {gold}", f"Users who hold the badge: {len(holders)}"],
                ["Question title", "Created", "Asked by", "Asker first awarded the badge"], rows)
    if s == "H2":
        rows = []
        for q in gold:
            title, created, _, acc = _question(db, q)
            rows.append([title, _tags(db, q), "yes" if acc else "no"])
        return ([f"Correct answer: {len(gold)} question(s)"], ["Question title", "Tags", "Accepted answer"], rows)
    if s == "H3":
        word = str(p["word"]).lower()
        rows = []
        for u in gold:
            name, rep, _ = _user(db, u)
            # the earliest answer whose plain text shows the word; if every matching answer has it only in markup
            # or code, the earliest matching answer's raw text around the word, tags visible (decision of 2026-12-05)
            plain = raw = None
            for aid, body, created in db.execute(
                    "SELECT id, body, creation_date FROM posts WHERE post_type_id = 2 AND owner_user_id = ? "
                    "ORDER BY creation_date, id", (u,)):
                if word not in set(union.tokens(body or "")):
                    continue
                text, found = extract(body, word)
                if found:
                    plain = (text, (created or "")[:10])
                    break
                if raw is None:
                    raw = (extract_raw(body, word), (created or "")[:10])
            if plain is not None:
                rows.append([name, str(rep), plain[1], plain[0]])
            elif raw is not None:
                rows.append([name, str(rep), raw[1], raw[0] + " (the word is only in markup or code in every answer of "
                                                       "this user that contains it; raw text shown, tags included)"])
            else:
                rows.append([name, str(rep), "", "(no answer of this user contains the word)"])
        return ([f"Correct answer: {len(gold)} user(s)"], ["User", "Reputation", "Answer date", "Extract of the answer"], rows)
    if s == "H4":
        rows = []
        for u in gold:
            name, _, up = _user(db, u)
            q = _one(db, "SELECT title, creation_date FROM posts WHERE post_type_id = 1 AND owner_user_id = ? "
                         "AND substr(creation_date, 1, 4) = ? ORDER BY creation_date, id", (u, str(p["year"])))
            rows.append([name, str(up), (q[0] or "(no title)") if q else "(no question in the year)",
                         (q[1] or "")[:10] if q else ""])
        return ([f"Correct answer: {len(gold)} user(s)"], ["User", "Up-votes cast", f"A question asked in {p['year']}", "Created"], rows)
    return generic(c, rec)


def generic(c: questions.Ctx, rec: dict) -> tuple[list[str], list[str], list[list[str]]]:
    db, gold, ent = c.db, rec.get("gold"), rec.get("entity")
    if rec.get("answer_type") != "ids":
        return [f"Correct answer: {gold}"], [], []
    if not gold:
        return ["Correct answer: empty (no items)"], [], []
    if ent == "user":
        return ([f"Correct answer: {len(gold)} user(s)"], ["User", "Reputation"],
                [[_user(db, u)[0], str(_user(db, u)[1])] for u in gold])
    if ent == "question":
        rows = []
        for q in gold:
            title, created, score, _ = _question(db, q)
            rows.append([title, str(score), created])
        return [f"Correct answer: {len(gold)} question(s)"], ["Question title", "Score", "Created"], rows
    return [f"Correct answer: {len(gold)} {ent}(s)"], [str(ent).capitalize()], [[str(v)] for v in gold]


# ----------------------------------------------------------------------------- the page

CSS = """body{font-family:Georgia,serif;max-width:60em;margin:2em auto;padding:0 1em;color:#111;line-height:1.4}
h1{font-size:1.5em}h2{font-size:1.2em;margin-top:2em;border-bottom:1px solid #999}h3{font-size:1em;margin-bottom:.2em}
.dry{border:2px solid #a00;padding:.5em;font-weight:bold}.reading{font-style:italic}.q{page-break-inside:avoid;margin-bottom:1.5em}
.text{font-size:1.05em}table{border-collapse:collapse;width:100%;font-size:.9em}td,th{border:1px solid #bbb;padding:.2em .4em;
text-align:left;vertical-align:top}th{background:#eee}footer{margin-top:3em;font-size:.8em;color:#555}
@media print{body{margin:0;max-width:none}h2{page-break-before:auto}}"""


def _e(s) -> str:
    return html.escape("" if s is None else str(s))


def render_html(sections: list[tuple[str, list[tuple[dict, tuple]]]], dry: bool, second: bool, fingerprint: str) -> str:
    n = sum(len(qs) for _, qs in sections)
    out = ["<!DOCTYPE html>", '<html lang="en"><head><meta charset="utf-8">',
           f"<title>HeteroRAG reading sheet{' (second sheet)' if second else ''}</title>", f"<style>{CSS}</style>",
           "</head><body>", f"<h1>HeteroRAG reading check{': second sheet (replacements)' if second else ''}</h1>"]
    if dry:
        out.append('<p class="dry">DRY RUN: not the registered questions</p>')
    out.append(f"<p>{n} question(s). For each, answer A (can it be read in more than one reasonable way?) and B (does "
               f"the correct answer look right under the reading stated for its shape?), as in your instructions. The "
               f"data is the April 2024 copy of the Stack Exchange &ldquo;{_e(COMMUNITY)}&rdquo; community. "
               f"In an extract, the "
               f"word is marked &#10214;like this&#10215;.</p>")
    for s, qs in sections:
        out.append(f"<h2>{_e(s)}</h2>")
        if s in READINGS:
            out.append(f'<p class="reading">Reading: {_e(READINGS[s])}</p>')
        for rec, (summary, cols, rows) in qs:
            out.append('<section class="q">')
            out.append(f"<h3>{_e(rec['question_id'])}</h3>")
            out.append(f'<p class="text">{_e(rec["text"])}</p>')
            out += [f"<p>{_e(x)}</p>" for x in summary]
            if cols:
                out.append("<table><thead><tr><th>#</th>" + "".join(f"<th>{_e(c)}</th>" for c in cols) + "</tr></thead><tbody>")
                out += [f"<tr><td>{i}</td>" + "".join(f"<td>{_e(v)}</td>" for v in r) + "</tr>" for i, r in enumerate(rows, 1)]
                out.append("</tbody></table>")
            out.append("</section>")
    out.append(f"<footer>Made {date.today().isoformat()} by benchmark_v2.reading_sheet from the question records and "
               f"the oracle ({_e(fingerprint)}); no output of the system under test was read.</footer>")
    out.append("</body></html>")
    return "\n".join(out) + "\n"


def build(recs: list[dict], db, shapes: tuple[str, ...], ids: list[str] | None) -> tuple[list, bool]:
    fp = questions.oracle_fingerprint(db)
    if any(r.get("split") == "test" for r in recs):
        raise Refused("a question record of the test split")
    other = sorted({r.get("oracle") for r in recs if r.get("oracle") != fp})
    if other:
        raise Refused(f"records made on another oracle ({other}; this oracle is {fp})")
    chosen = [r for r in recs if shape(r) in shapes and (ids is None or r["question_id"] in ids)]
    if ids is not None:
        missing = sorted(set(ids) - {r["question_id"] for r in chosen})
        if missing:
            raise Refused(f"ids not found among the selected shapes: {missing}")
    if not chosen:
        raise Refused("no question selected")
    c = questions.Ctx(db, 0, questions.T_INDEPENDENT, questions.H_BENCH)
    sections = []
    for s in shapes:
        qs = sorted((r for r in chosen if shape(r) == s), key=lambda r: r["question_id"])
        if qs:
            sections.append((s, [(r, facts(c, r)) for r in qs]))
    dry = any(not r["question_id"].startswith(FRESH_PREFIX) for r in chosen)
    return sections, dry


def check_outputs(html_out: Path, csv_out: Path) -> None:
    for p in (html_out, csv_out):
        if p.exists():
            raise Refused(f"refusing to overwrite an existing file: {p}")
        if p.name.startswith("questions_v2_dev") or "test" in p.name.lower():
            raise Refused(f"the output is named like a dev question file or a test file: {p.name}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", action="append", required=True, help="question records, JSON lines (repeatable)")
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--out", required=True, help="the HTML sheet; the CSV form is written beside it (.csv)")
    ap.add_argument("--shapes", help="template ids or groups H, FC, N1, REPEAT, ALL (default: H)")
    ap.add_argument("--ids", help="comma-separated question ids: a second sheet with these questions only")
    community.add_argument(ap)
    args = ap.parse_args(argv)
    profile = community.select(args.community)
    html_out = Path(args.out)
    csv_out = html_out.with_suffix(".csv")
    try:
        check_outputs(html_out, csv_out)
        shapes = expand_shapes(args.shapes)
        recs = [json.loads(line) for f in args.questions for line in Path(f).read_text().splitlines() if line.strip()]
        ids = [x.strip() for x in args.ids.split(",") if x.strip()] if args.ids else None
        db = union.open_union(args.oracle)
        try:
            problem = community.oracle_problem(profile, questions.oracle_fingerprint(db), args.community is not None)
            if problem:
                raise Refused(problem)
            sections, dry = build(recs, db, shapes, ids)
            fp = questions.oracle_fingerprint(db)
        finally:
            db.close()
    except Refused as e:
        print(f"refused: {e}; nothing written", file=sys.stderr)
        return 2
    html_out.parent.mkdir(parents=True, exist_ok=True)
    with open(html_out, "x", encoding="utf-8") as f:
        f.write(render_html(sections, dry, ids is not None, fp))
    with open(csv_out, "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for _, qs in sections:
            for rec, _ in qs:
                w.writerow([rec["question_id"], "", "", "", ""])
    n = sum(len(qs) for _, qs in sections)
    print(f"{n} question(s) in {len(sections)} shape(s){' (DRY RUN: not the registered questions)' if dry else ''}")
    print(f"sheet written to {html_out}\nanswer form written to {csv_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
