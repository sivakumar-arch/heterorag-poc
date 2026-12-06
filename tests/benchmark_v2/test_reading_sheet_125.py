"""Batch 125 (build item 13): the reading sheet, on the synthetic oracle (``world`` fixture).

H1, H2, S1, S2 and the REPEAT and N1 shapes come from the generator at the scaled thresholds (T = 10, H = 40); H3 and
H4 records are made by hand from the synthetic data, because the generator yields none of them there.
"""
import csv
import json
from pathlib import Path

import pytest

from benchmark_v2 import questions, reading_sheet, union
from tests.benchmark_v2.test_questions import world  # noqa: F401  (fixture)

T, H = 10, 40


def _hand_h3_h4(db, fp):
    """H3: a user with two or more answers, the word taken from a later answer and absent from the earliest one,
    so the sheet must search by the gold's tokenizer. H4: a user with questions in two years, the later year, so the
    sheet must filter by year."""
    h3 = word = None
    for (u,) in db.execute("SELECT owner_user_id FROM posts WHERE post_type_id = 2 AND owner_user_id IS NOT NULL "
                           "GROUP BY owner_user_id HAVING COUNT(*) >= 2 ORDER BY owner_user_id"):
        bodies = [b for (b,) in db.execute("SELECT body FROM posts WHERE post_type_id = 2 AND owner_user_id = ? "
                                           "ORDER BY creation_date, id", (u,))]
        later = set().union(*(set(union.tokens(b or "")) for b in bodies[1:])) - set(union.tokens(bodies[0] or ""))
        if later:
            word = sorted(later, key=lambda w: (-len(w), w))[0]
            rep = db.execute("SELECT reputation FROM users WHERE id = ?", (u,)).fetchone()[0]
            h3 = {"question_id": "H3-001", "template": "H3", "params": {"word": word, "number": rep + 1}, "gold": [u],
                  "text": f"Which users with a reputation under {rep + 1} wrote an answer containing \"{word}\"?"}
            break
    h4 = None
    for (u,) in db.execute("SELECT owner_user_id FROM posts WHERE post_type_id = 1 AND owner_user_id IS NOT NULL "
                           "GROUP BY owner_user_id HAVING COUNT(DISTINCT substr(creation_date, 1, 4)) >= 2 "
                           "ORDER BY owner_user_id"):
        year = db.execute("SELECT MAX(substr(creation_date, 1, 4)) FROM posts WHERE post_type_id = 1 "
                          "AND owner_user_id = ?", (u,)).fetchone()[0]
        up = db.execute("SELECT up_votes FROM users WHERE id = ?", (u,)).fetchone()[0]
        h4 = {"question_id": "H4-001", "template": "H4", "params": {"year": int(year), "number": up}, "gold": [u],
              "text": f"Which users who asked a question in {year} have cast at least {up} up-votes?"}
        break
    assert h3 and h4, "the synthetic oracle lacks the users the H3 and H4 tests need"
    base = {"split": "dev", "oracle": fp, "answer_type": "ids", "entity": "user"}
    return dict(base, **h3), dict(base, **h4), word


@pytest.fixture()
def recs(world):
    _, db, _ = world
    ts = [t for t in questions.all_templates() if t.id in ("H1", "H2", "S1", "S2", "D01", "D04", "D07", "D01E")]
    out, _ = questions.build_records(ts, db, seed=11, per_template=2, t_independent=T, h_cap=H)
    h3, h4, word = _hand_h3_h4(db, questions.oracle_fingerprint(db))
    return out + [h3, h4], word


@pytest.fixture()
def qfile(recs, tmp_path):
    rs, _ = recs
    p = tmp_path / "sample.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rs))
    return p


def _run(world, qfile, tmp_path, *extra, name="sheet.html"):
    _, _, db_path = world
    out = tmp_path / name
    rc = reading_sheet.main(["--questions", str(qfile), "--oracle", str(db_path), "--out", str(out), *extra])
    return rc, out


def test_default_sheet_has_h1_to_h4_only_and_a_csv_form(world, qfile, recs, tmp_path):
    rc, out = _run(world, qfile, tmp_path)
    assert rc == 0
    page = out.read_text()
    rs, _ = recs
    h_ids = [r["question_id"] for r in rs if r["template"] in ("H1", "H2", "H3", "H4")]
    other = [r["question_id"] for r in rs if r["template"] not in ("H1", "H2", "H3", "H4")]
    assert h_ids and all(f"<h3>{i}</h3>" in page for i in h_ids)
    assert not any(f"<h3>{i}</h3>" in page for i in other)
    rows = list(csv.reader(out.with_suffix(".csv").open()))
    assert tuple(rows[0]) == reading_sheet.CSV_COLUMNS == ("Label", "A: another reading?", "B: answer looks right?",
                                                          "Confidence (1 to 5)", "Note")
    assert sorted(r[0] for r in rows[1:]) == sorted(h_ids) and all(r[1:] == ["", "", "", ""] for r in rows[1:])


def test_page_is_static(world, qfile, tmp_path):
    _, out = _run(world, qfile, tmp_path, "--shapes", "ALL")
    page = out.read_text().lower()
    for bad in ("<script", "<link", " src=", "http://", "https://", "@import", "url("):
        assert bad not in page, bad
    assert page.startswith("<!doctype html>") and "@media print" in page


def test_dry_run_line_without_the_fresh_prefix_and_none_with_it(world, qfile, recs, tmp_path):
    _, out = _run(world, qfile, tmp_path)
    assert "DRY RUN: not the registered questions" in out.read_text()
    rs, _ = recs
    fresh = tmp_path / "fresh.jsonl"
    fresh.write_text("".join(json.dumps(dict(r, question_id="F-" + r["question_id"])) + "\n" for r in rs))
    _, out2 = _run(world, fresh, tmp_path, name="fresh_sheet.html")
    assert "DRY RUN" not in out2.read_text()


def test_h1_shows_the_count_holders_and_the_counted_questions(world, recs, tmp_path):
    _, db, _ = world
    rs, _ = recs
    h1 = next(r for r in rs if r["template"] == "H1")
    c = questions.Ctx(db, 0, questions.T_INDEPENDENT, questions.H_BENCH)
    summary, cols, rows = reading_sheet.facts(c, h1)
    assert summary[0] == f"Correct answer: {h1['gold']}" and summary[1].startswith("Users who hold the badge: ")
    assert len(rows) == h1["gold"] and cols[-1] == "Asker first awarded the badge"
    assert all(r[3] for r in rows)                                       # every asker holds the badge


def test_h1_count_that_differs_from_the_record_is_refused(world, recs):
    _, db, _ = world
    rs, _ = recs
    h1 = dict(next(r for r in rs if r["template"] == "H1"))
    h1["gold"] += 1
    with pytest.raises(reading_sheet.Refused, match="H1 count"):
        reading_sheet.facts(questions.Ctx(db, 0, 200, 10_000), h1)


def test_h2_h3_h4_rows(world, recs):
    _, db, _ = world
    rs, word = recs
    c = questions.Ctx(db, 0, 200, 10_000)
    h2 = next(r for r in rs if r["template"] == "H2")
    _, cols, rows = reading_sheet.facts(c, h2)
    assert cols == ["Question title", "Tags", "Accepted answer"] and len(rows) == len(h2["gold"])
    assert all(r[2] in ("yes", "no") for r in rows) and all(h2["params"]["tag"] in r[1] for r in rows)
    h3 = next(r for r in rs if r["template"] == "H3")
    _, cols, rows = reading_sheet.facts(c, h3)
    assert cols[0] == "User" and "⟦" in rows[0][3] and word.lower() in rows[0][3].lower()
    h4 = next(r for r in rs if r["template"] == "H4")
    _, cols, rows = reading_sheet.facts(c, h4)
    assert cols[1] == "Up-votes cast" and int(rows[0][1]) >= h4["params"]["number"] and rows[0][3].startswith(str(h4["params"]["year"]))


def test_extract_marks_a_whole_word_and_reports_markup_only_matches():
    text, found = reading_sheet.extract("<p>one two the p-value three four</p>", "value", n=2)
    assert found and text == "two the p-⟦value⟧ three four"      # hyphen-joined: stays joined
    _, found = reading_sheet.extract("<p>values only</p>", "value")
    assert not found


def test_shape_groups_and_unknown_shapes():
    assert reading_sheet.expand_shapes(None) == ("H1", "H2", "H3", "H4")
    assert reading_sheet.expand_shapes("S1,N1") == ("S1", "D01E", "D05E")
    assert reading_sheet.expand_shapes("REPEAT") == ("D01", "D05", "D07", "D04")
    with pytest.raises(reading_sheet.Refused):
        reading_sheet.expand_shapes("H9")


def test_other_shapes_are_listed_by_label(world, qfile, recs, tmp_path):
    rc, out = _run(world, qfile, tmp_path, "--shapes", "S1,S2,N1,REPEAT")
    page = out.read_text()
    rs, _ = recs
    assert rc == 0 and all(f"<h3>{r['question_id']}</h3>" in page for r in rs if r["template"] in ("S1", "S2", "D01", "D04", "D07", "D01E"))
    if any(r["template"] == "D01E" and not r["gold"] for r in rs):
        assert "Correct answer: empty (no items)" in page


def test_second_sheet_with_ids(world, qfile, recs, tmp_path):
    rs, _ = recs
    one = next(r["question_id"] for r in rs if r["template"] == "H2")
    rc, out = _run(world, qfile, tmp_path, "--ids", one, name="second.html")
    page = out.read_text()
    assert rc == 0 and "second sheet (replacements)" in page and page.count("<h3>") == 1
    rc, _ = _run(world, qfile, tmp_path, "--ids", "NOPE-1", name="second2.html")
    assert rc == 2


def test_escaping(world, recs, tmp_path):
    rs, _ = recs
    r = dict(next(r for r in rs if r["template"] == "H2"), text='Which <b>questions</b> & "more"?')
    page = reading_sheet.render_html([("H2", [(r, (["x"], ["Question title"], [["<i>t</i>"]]))])], False, False, "fp")
    assert "<b>questions</b>" not in page and "&lt;b&gt;questions&lt;/b&gt;" in page and "&lt;i&gt;t&lt;/i&gt;" in page


@pytest.mark.parametrize("name", ["questions_v2_dev_sheet.html", "sheet_test.html"])
def test_refuses_dev_or_test_like_output_names(world, qfile, tmp_path, name):
    rc, out = _run(world, qfile, tmp_path, name=name)
    assert rc == 2 and not out.exists()


def test_refuses_to_overwrite(world, qfile, tmp_path):
    (tmp_path / "sheet.csv").write_text("keep\n")
    rc, out = _run(world, qfile, tmp_path)
    assert rc == 2 and not out.exists() and (tmp_path / "sheet.csv").read_text() == "keep\n"
    rc, out = _run(world, qfile, tmp_path, name="other.html")
    assert rc == 0
    rc, _ = _run(world, qfile, tmp_path, name="other.html")
    assert rc == 2


def test_refuses_test_split_and_another_oracle(world, recs, tmp_path):
    rs, _ = recs
    bad_split = tmp_path / "split.jsonl"
    bad_split.write_text("".join(json.dumps(r) + "\n" for r in rs) + json.dumps(dict(rs[0], question_id="X", split="test")) + "\n")
    rc, _ = _run(world, bad_split, tmp_path, name="a.html")
    assert rc == 2
    bad_oracle = tmp_path / "oracle.jsonl"
    bad_oracle.write_text("".join(json.dumps(dict(r, oracle="0000000000000000")) + "\n" for r in rs))
    rc, _ = _run(world, bad_oracle, tmp_path, name="b.html")
    assert rc == 2


def test_command_line_reads_no_result_file(world, qfile, tmp_path):
    with pytest.raises(SystemExit):
        reading_sheet.main(["--questions", str(qfile), "--oracle", "x", "--out", str(tmp_path / "s.html"),
                            "--results", "r.json"])


def test_dry_run_flag_looks_only_at_the_selected_shapes(world, recs, tmp_path):
    rs, _ = recs
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text("".join(json.dumps(dict(r, question_id=("F-" + r["question_id"]) if r["template"] in
                                             ("H1", "H2", "H3", "H4") else r["question_id"])) + "\n" for r in rs))
    rc, out = _run(world, mixed, tmp_path, name="mixed.html")
    assert rc == 0 and "DRY RUN" not in out.read_text()


# ------------------------------------------------------------------ Batch 126: H3 answers with the word in plain text

def _h3_db(world, tmp_path, answers):
    """A copy of the synthetic oracle with user 990001 and the given answers (creation date, body) added."""
    import shutil
    import sqlite3
    _, _, db_path = world
    copy = tmp_path / "h3.sqlite"
    shutil.copy(db_path, copy)
    con = sqlite3.connect(copy)
    con.execute("INSERT INTO users (id, reputation, display_name, up_votes) VALUES (990001, 50, 'tester', 0)")
    for i, (created, body) in enumerate(answers):
        con.execute("INSERT INTO posts (id, post_type_id, creation_date, body, owner_user_id) VALUES (?, 2, ?, ?, 990001)",
                    (990100 + i, created, body))
    con.commit()
    con.close()
    return union.open_union(str(copy))


H3_REC = {"question_id": "H3-900", "template": "H3", "params": {"word": "glmer", "number": 51}, "gold": [990001]}


def test_h3_prefers_an_answer_with_the_word_in_plain_text(world, tmp_path):
    db = _h3_db(world, tmp_path, [("2015-01-01T00:00:00", "<p>Try this:</p><pre><code>m &lt;- glmer(y ~ x)</code></pre>"),
                                  ("2016-02-02T00:00:00", "<p>I would fit the model with glmer and a random slope.</p>")])
    _, _, rows = reading_sheet.facts(questions.Ctx(db, 0, 200, 10_000), H3_REC)
    assert rows[0][2] == "2016-02-02" and "⟦glmer⟧" in rows[0][3] and "markup or code" not in rows[0][3]


def test_h3_falls_back_to_raw_text_with_tags_and_the_word_marked(world, tmp_path):
    db = _h3_db(world, tmp_path, [("2015-01-01T00:00:00", "<p>Try this:</p><pre><code>m &lt;- glmer(y ~ x)</code></pre>"),
                                  ("2016-02-02T00:00:00", "<p>Another code-only one:</p><code>glmer(z ~ 1)</code>")])
    _, _, rows = reading_sheet.facts(questions.Ctx(db, 0, 200, 10_000), H3_REC)
    text = rows[0][3]
    assert rows[0][2] == "2015-01-01" and "<code>" in text and "⟦glmer⟧" in text
    assert "only in markup or code" in text and "m <- " in text                       # entities decoded, tags kept


def test_extract_raw_marks_the_word_and_keeps_tags():
    assert reading_sheet.extract_raw("<pre><code>x = value(1)</code></pre>", "value") == \
        "<pre><code>x = ⟦value⟧(1)</code></pre>"
    assert reading_sheet.extract_raw("<p>nothing here</p>", "value") == "<p>nothing here</p>"
