"""Batch 120: the substring reading stored on every D05 and D05E record (decision of 2026-11-29, as for H3), its
validation query, and the annotated copy of an existing questions file."""
import json
import shutil
import sqlite3

import pytest

from benchmark_v2 import annotate_alternatives as aa
from benchmark_v2 import catalogue_d, catalogue_n1, questions, union
from benchmark_v2.ambiguity import match
from benchmark_v2.questions import Ctx, oracle_fingerprint
from benchmark_v2.reference_queries import ALTERNATIVE_QUERIES
from benchmark_v2.run_slice import answer_digest
from heterorag.federation.answer import Answer
from tests.benchmark_v2.test_questions import world  # noqa: F401  (fixture)

T, H = 10, 40
ALT = ("alt_golds", "alt_differs", "alt_source")


def gen(db, templates=(catalogue_d.D05,)):
    return questions.build_records(list(templates), db, seed=11, per_template=4, t_independent=T, h_cap=H)[0]


def substring_set(db, tag, word):
    tagged = {q for (q,) in db.execute("SELECT question_id FROM v_tagged WHERE tag = ?", (tag,))}
    return sorted(q for q, t in db.execute("SELECT post_id, title FROM v_question_docs")
                  if q in tagged and any(word.lower() in tok for tok in union.tokens(t)))


def test_every_d05_record_carries_the_substring_reading_and_nothing_else_changes(world, monkeypatch):
    _, db, _ = world
    recs = gen(db)
    assert recs and questions.GENERATOR_VERSION == "2.8"   # 2.8 since Batch 127 (D01 threshold rule)
    for r in recs:
        want = substring_set(db, r["params"]["tag"], r["params"]["word"])
        assert r["alt_golds"]["substring"] == want and set(r["gold"]) <= set(want)
        assert r["alt_differs"]["substring"] == (set(want) != set(r["gold"]))
    monkeypatch.setattr(catalogue_d, "d05_alternatives", lambda c, p, main: {})
    plain = gen(db)
    strip = lambda rs: [{k: v for k, v in r.items() if k not in ALT} for r in rs]
    assert strip(recs) == strip(plain)                    # ids, texts, parameters, plans, golds and draw unchanged


@pytest.fixture(scope="module")
def infix_db(world, tmp_path_factory):
    """A copy of the oracle in which three tagged questions outside a D05 gold carry the word inside a token."""
    _, db, db_path = world
    rec = gen(db)[0]
    tag, word = rec["params"]["tag"], rec["params"]["word"]
    tagged = sorted({q for (q,) in db.execute("SELECT question_id FROM v_tagged WHERE tag = ?", (tag,))} - set(rec["gold"]))
    path = tmp_path_factory.mktemp("d05alt") / "oracle.sqlite"
    shutil.copy(db_path, path)
    con = sqlite3.connect(path)
    for q, extra in zip(tagged[:3], (f" a{word}", f" {word}ical", f" pre{word}post")):
        con.execute("UPDATE posts SET title = title || ? WHERE id = ?", (extra, q))
    con.commit()
    con.close()
    d = union.open_union(str(path))
    yield d, rec, set(tagged[:3])
    d.close()


def test_a_word_inside_a_title_token_enters_the_reading_and_not_the_gold(infix_db):
    db, rec, added = infix_db
    extra = catalogue_d.d05_alternatives(Ctx(db, 1), rec["params"], set(rec["gold"]))
    assert set(extra["alt_golds"]["substring"]) == set(rec["gold"]) | added
    assert extra["alt_differs"] == {"substring": True}


def test_d05e_carries_the_same_reading(infix_db):
    db, rec, added = infix_db
    gold = catalogue_n1.d05e_gold(Ctx(db, 1), rec["params"])
    assert set(gold.extra["alt_golds"]["substring"]) == set(gold.value) | added


def test_the_reading_is_validated_with_a_wildcard_on_the_title():
    for t in ("D05", "D05E"):
        q = ALTERNATIVE_QUERIES[t]["substring"]({"tag": "r", "word": "Symmetric"})
        body = json.loads(q["b"])
        assert body["query"]["bool"]["filter"][1] == {"wildcard": {"title": {"value": "*symmetric*"}}}
        assert "TAGGED_WITH" in q["a"]


def old_file(tmp_path, recs):
    p = tmp_path / "old.jsonl"
    p.write_text("".join(json.dumps({k: v for k, v in r.items() if k not in ALT or r["template"] not in ("D05", "D05E")})
                         + "\n" for r in recs))
    return p


def test_the_annotated_copy_adds_only_the_reading_and_keeps_the_oracle_fingerprint(infix_db, world, tmp_path, capsys):
    db, rec, added = infix_db
    _, wdb, wpath = world
    recs = gen(wdb, (catalogue_d.D05, catalogue_d.D01))
    for r in recs:                                         # the records name the annotating oracle
        r["oracle"] = oracle_fingerprint(db)
    src = old_file(tmp_path, recs)
    path = db.execute("PRAGMA database_list").fetchall()
    oracle = [p for _, name, p in path if name == "main"][0]
    out = tmp_path / "new.jsonl"
    assert aa.main(["--oracle", oracle, "--questions", str(src), "--out", str(out)]) == 0
    old = [json.loads(x) for x in src.read_text().splitlines()]
    new = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(old) == len(new)
    for a, b in zip(old, new):
        assert {k: v for k, v in b.items() if k not in ALT} == {k: v for k, v in a.items() if k not in ALT}
        if a["template"] == "D05":
            assert b["alt_source"] == aa.SOURCE
            assert b["alt_golds"]["substring"] == substring_set(db, a["params"]["tag"], a["params"]["word"])
        else:
            assert b == a
    assert {r["oracle"] for r in old + new} == {oracle_fingerprint(db)}     # mixing the two files: one fingerprint
    assert "every other field unchanged" in capsys.readouterr().out


def test_the_ambiguity_rule_reads_the_annotated_reading(infix_db):
    db, rec, added = infix_db
    old = {k: v for k, v in rec.items() if k not in ALT}
    new, counts = aa.annotate([old], Ctx(db, 1), oracle_fingerprint(db))
    assert counts["annotated"] == 1 and counts["differs"] == 1
    sub = new[0]["alt_golds"]["substring"]
    row = {"question_id": rec["question_id"], "outcome": "wrong", "answer_digest": answer_digest(Answer("ids", sub))}
    assert match(row, new[0]) == "substring"
    assert match(row, old) is None


def test_refusals(infix_db, tmp_path, capsys):
    db, rec, _ = infix_db
    with pytest.raises(aa.InputError, match="another oracle"):
        aa.annotate([{**rec, "oracle": "0000"}], Ctx(db, 1), oracle_fingerprint(db))
    src = tmp_path / "q.jsonl"
    src.write_text(json.dumps(rec) + "\n")
    assert aa.main(["--oracle", "x", "--questions", str(src), "--out", str(src)]) == aa.EXIT_INPUT
    out = tmp_path / "exists.jsonl"
    out.write_text("keep")
    assert aa.main(["--oracle", "x", "--questions", str(src), "--out", str(out)]) == aa.EXIT_INPUT
    assert out.read_text() == "keep"
    err = capsys.readouterr().err
    assert "must not be the input" in err and "never overwritten" in err


def test_a_record_that_already_has_the_reading_keeps_it(infix_db):
    db, rec, _ = infix_db
    kept = {**rec, "alt_golds": {"substring": [1]}, "alt_differs": {"substring": True}}
    new, counts = aa.annotate([kept], Ctx(db, 1), oracle_fingerprint(db))
    assert new == [kept] and counts["kept"] == 1


def test_the_reading_ignores_case_in_the_word(infix_db):
    db, rec, added = infix_db
    upper = {**rec["params"], "word": rec["params"]["word"].upper()}
    assert catalogue_d.d05_alternatives(Ctx(db, 1), upper, set(rec["gold"]))["alt_golds"]["substring"] == \
        sorted(set(rec["gold"]) | added)
