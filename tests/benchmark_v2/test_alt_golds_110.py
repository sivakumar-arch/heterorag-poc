"""Batch 110: alternative golds (H1, H2, H3), the wording variant field, the ambiguity rule, and the report-only
native check of the alternative golds (v1.8 items 74, 75, 78 to 81; decisions of 2026-11-28)."""
import json
import re
import shutil
import sqlite3
from datetime import datetime

import pytest

from benchmark_v2 import ambiguity as amb, catalogue_fc as fc, questions, union, variant_check
from benchmark_v2.questions import Ctx, alt_golds, id_hash, variant_of
from benchmark_v2.run_slice import answer_digest
from benchmark_v2.validate_instances import validate
from heterorag.federation import Executor, FetchResult, Store
from heterorag.federation.answer import Answer
from tests.benchmark_v2.test_questions import world  # noqa: F401  (fixture)

HH = 1000
WORD = "heteroskedastic"


@pytest.fixture(scope="module")
def path(world, tmp_path_factory):
    _, _, db_path = world
    p = tmp_path_factory.mktemp("alt110") / "oracle.sqlite"
    shutil.copy(db_path, p)
    con = sqlite3.connect(p)
    # badges awarded over several years and months, so the time-of-asking readings differ from the main gold
    con.execute("UPDATE badges SET date = printf('%04d-%02d-01T00:00:00.000', 2014 + id % 7, 1 + id % 12)")
    answers = [i for (i,) in con.execute("SELECT id FROM posts WHERE post_type_id = 2 AND body <> '' ORDER BY id")]
    for k, a in enumerate(answers[:60]):
        extra = f" <p>{WORD}</p>" if k < 25 else f" <p>{WORD}ity</p>"        # 35 bodies only by substring
        con.execute("UPDATE posts SET body = body || ? WHERE id = ?", (extra, a))
    con.commit()
    con.close()
    return str(p)


@pytest.fixture(scope="module")
def db(path):
    d = union.open_union(path)
    yield d
    d.close()


def gen(db, templates, per, h=HH):
    return questions.build_records(templates, db, seed=11, per_template=per, t_independent=10, h_cap=h)


def _first(db) -> dict:
    out: dict = {}
    for name, u, d in db.execute("SELECT name, user_id, date FROM badges"):
        t = datetime.fromisoformat(d)
        if t < out.get((name, u), datetime.max):
            out[(name, u)] = t
    return out


# ---------------------------------------------------------------- H1

def test_h1_alternatives_are_counted_sets_computed_independently(db):
    recs, reps = gen(db, [fc.H1], 6)
    assert recs
    first = _first(db)
    asker = dict(db.execute("SELECT question_id, user_id FROM v_asked"))
    created = {q: datetime.fromisoformat(d) for q, d in db.execute("SELECT id, creation_date FROM v_questions")}
    differs_seen = 0
    for r in recs:
        b, y = r["params"]["badge"], r["params"]["year"]
        holders = {u for (bn, u) in first if bn == b}
        counted = {q for q, u in asker.items() if u in holders and created[q].year == y}
        assert r["gold"] == len(counted)
        f = {q: first[(b, asker[q])] for q in counted}
        want = {"held_when_asked": {q for q in counted if f[q] <= created[q]},
                "awarded_before_year": {q for q in counted if f[q] < datetime(y, 1, 1)},
                "awarded_by_end_of_year": {q for q in counted if f[q] < datetime(y + 1, 1, 1)}}
        assert r["alt_golds"] == {k: {"count": len(v), "set": sorted(v)} for k, v in want.items()}
        assert r["alt_differs"] == {k: v != counted for k, v in want.items()}
        differs_seen += sum(r["alt_differs"].values())
    assert differs_seen >= 1
    text = questions.render_report(reps, 6)
    assert "alternative gold differs from the main gold: awarded_before_year" in text


def _ctx_with(first, created, asker) -> Ctx:
    c = Ctx(None, 1)
    c._cache.update({"fc_first_award": first, "fc_question_created": created, "asker_of": asker})
    return c


def test_h1_earliest_award_and_the_boundaries():
    t = datetime.fromisoformat
    first = {"B": {1: t("2015-03-01T00:00:00"), 2: t("2014-12-31T23:59:59"), 3: t("2015-06-01T12:00:00")}}
    created = {11: t("2015-02-01T00:00:00"), 12: t("2015-04-01T00:00:00"), 21: t("2015-01-10T00:00:00"),
               31: t("2015-06-01T12:00:00")}                       # 31: asked in the same second as the award
    asker = {11: 1, 12: 1, 21: 2, 31: 3}
    out = fc.h1_alternatives(_ctx_with(first, created, asker), {"badge": "B", "year": 2015}, {11, 12, 21, 31})
    sets = {k: set(v["set"]) for k, v in out["alt_golds"].items()}
    assert sets == {"held_when_asked": {12, 21, 31}, "awarded_before_year": {21},
                    "awarded_by_end_of_year": {11, 12, 21, 31}}
    assert out["alt_differs"] == {"held_when_asked": True, "awarded_before_year": True,
                                  "awarded_by_end_of_year": False}


def test_first_award_takes_the_earliest_of_repeated_awards():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE badges (name TEXT, user_id INTEGER, date TEXT)")
    con.executemany("INSERT INTO badges VALUES (?, ?, ?)", [("B", 1, "2016-01-01T00:00:00.000"),
                                                            ("B", 1, "2015-05-05T00:00:00.000"),
                                                            ("C", 1, "2019-01-01T00:00:00.000")])
    got = fc._first_award(Ctx(con, 1))
    assert got == {"B": {1: datetime(2015, 5, 5)}, "C": {1: datetime(2019, 1, 1)}}


# ---------------------------------------------------------------- H3

def test_h3_substring_alternative(db):
    recs, _ = gen(db, [fc.H3], 6)
    mine = [r for r in recs if r["params"]["word"] == WORD]
    assert recs and all("substring" in r["alt_golds"] for r in recs)
    rep = dict(db.execute("SELECT id, reputation FROM v_users"))
    author = dict(db.execute("SELECT answer_id, user_id FROM v_answered"))
    for r in recs:
        w, n = r["params"]["word"], r["params"]["number"]
        ans = {a for a, b in db.execute("SELECT id, body FROM posts WHERE post_type_id = 2 AND body <> ''")
               if any(w in tok for tok in union.tokens(b))}
        want = sorted({author[a] for a in ans if a in author and rep.get(author[a], 0) < n})
        assert r["alt_golds"]["substring"] == want
        assert set(r["gold"]) <= set(want)
        assert r["alt_differs"]["substring"] == (set(want) != set(r["gold"]))
    assert all(r["alt_differs"]["substring"] for r in mine)       # 35 bodies carry the word only inside a token


def test_h3_substring_matches_inside_tokens_only():
    c = Ctx(None, 1)
    c._cache["fc_answer_tokens"] = {"regress": frozenset({1}), "regression": frozenset({2}),
                                    "progress": frozenset({3}), "re": frozenset({5})}
    assert fc.h3_substring_answers(c, "regress") == {1, 2}
    assert fc.h3_substring_answers(c, "gress") == {1, 2, 3}


# ---------------------------------------------------------------- variant field

def test_every_record_carries_its_variant_and_the_former_rule_agrees(db):
    recs, _ = gen(db, [fc.H1, fc.H2, fc.H3, fc.S1, fc.S2], 4)
    for r in recs:
        assert r["text"] == r["paraphrases"][r["variant"]] and variant_of(r) == r["variant"]
    agree, differ = variant_check.check(recs)
    assert differ == [] and agree == len(recs)
    old = {k: v for k, v in recs[0].items() if k != "variant"}
    assert variant_of(old) == recs[0]["variant"]                    # 2.5 records: from the text
    swapped = dict(recs[1], question_id="X-001")                     # the id no longer decides
    assert variant_of(swapped) == recs[1]["variant"]


def test_variant_check_reports_a_disagreement(tmp_path):
    texts = ["a", "b", "c"]
    f = tmp_path / "q.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [
        {"question_id": "D05-001", "text": "a", "paraphrases": texts},
        {"question_id": "D05-002", "text": "a", "paraphrases": texts}]) + "\n")
    assert variant_check.main([str(f)]) == 1
    f.write_text(json.dumps({"question_id": "D05-002", "text": "b", "paraphrases": texts}) + "\n")
    assert variant_check.main([str(f)]) == 0


# ---------------------------------------------------------------- ambiguity rule

def _set_row(qid, outcome, ids, **kw):
    return {"question_id": qid, "outcome": outcome, "answer_digest": answer_digest(Answer("ids", list(ids))), **kw}


H1_PLAN = [{"id": "a", "op": "retrieve", "store": "sql", "output": "user", "kind": "set"},
           {"id": "d", "op": "intersect", "inputs": ["a", "a"], "output": "question", "kind": "set"},
           {"id": "e", "op": "count", "inputs": ["d"], "output": "number", "kind": "scalar"}]


def _count_row(qid, counted, value):
    return {"question_id": qid, "outcome": "wrong", "plan": {"steps": H1_PLAN},
            "answer_digest": {"type": "scalar", "value": value},
            "step_records": [{"step": "d", "value_size": len(counted), "value_hash": id_hash(counted)}]}


def test_ambiguity_is_an_exact_match_with_a_differing_stored_gold():
    qs = {
        "H2-001": {"template": "H2", "answer_type": "ids", "gold": [1, 2, 3, 4], "variant": 0,
                   "alt_golds": {"exclusive": [1, 2]}, "alt_differs": {"exclusive": True}},
        "H2-002": {"template": "H2", "answer_type": "ids", "gold": [1, 2], "variant": 1,   # generator 2.5 record
                   "gold_exclusive": [1], "text": "t1", "paraphrases": ["t0", "t1", "t2"]},
        "H3-001": {"template": "H3", "answer_type": "ids", "gold": [5], "variant": 2,
                   "alt_golds": {"substring": [5]}, "alt_differs": {"substring": False}},
        "S2-001": {"template": "S2", "answer_type": "ids", "gold": [7, 8], "variant": 0},
        "H1-001": {"template": "H1", "answer_type": "scalar", "gold": 5, "variant": 0,
                   "alt_golds": {"held_when_asked": {"count": 3, "set": [1, 2, 3]}},
                   "alt_differs": {"held_when_asked": True}},
        "H1-002": {"template": "H1", "answer_type": "scalar", "gold": 5, "variant": 1,
                   "alt_golds": {"held_when_asked": {"count": 3, "set": [1, 2, 3]}},
                   "alt_differs": {"held_when_asked": True}},
    }
    rows = [
        _set_row("H2-001", "wrong", [2, 1]),                                       # the exclusive set: ambiguity
        _set_row("H2-002", "partial_violated", [1]),                               # 2.5 key read: ambiguity
        _set_row("H3-001", "wrong", [5, 6]),                                       # not a stored gold: silent
        _set_row("S2-001", "wrong", [7], reader_class="other: ambiguous wording"), # a reader label decides nothing
        _count_row("H1-001", [1, 2, 3], 3),                                        # counted set equals: ambiguity
        _count_row("H1-002", [7, 8, 9], 3),                    # count 3 equals the alternative count, set differs
        _set_row("H2-001", "correct", [1, 2, 3, 4]),
    ]
    res = amb.analyse(rows, qs)
    assert res["per_shape"] == {"H1": {"ambiguity: held_when_asked": 1, "silent": 2, "still silent": 1},
                                "H2": {"ambiguity: exclusive": 2, "silent": 2},
                                "H3": {"silent": 1, "still silent": 1},
                                "S2": {"silent": 1, "still silent": 1}}
    assert [(c["question_id"], c["reading"]) for c in res["ambiguity"]] == [
        ("H2-001", "exclusive"), ("H2-002", "exclusive"), ("H1-001", "held_when_asked")]


def test_an_alternative_equal_to_the_main_gold_never_matches():
    rec = {"template": "H3", "answer_type": "ids", "gold": [5, 6], "alt_golds": {"substring": [5, 6]},
           "alt_differs": {"substring": False}}
    assert amb.match(_set_row("H3-001", "wrong", [5, 6]), rec) is None


def test_a_count_plan_without_a_recorded_counted_set_cannot_match():
    rec = {"template": "H1", "answer_type": "scalar", "gold": 5,
           "alt_golds": {"held_when_asked": {"count": 3, "set": [1, 2, 3]}}, "alt_differs": {"held_when_asked": True}}
    row = _count_row("H1-001", [1, 2, 3], 3)
    row["step_records"] = []
    assert amb.match(row, rec) is None
    row = _count_row("H1-001", [1, 2, 3], 3)
    row["plan"] = {"steps": H1_PLAN[:2]}                    # no count step: the count came from elsewhere
    assert amb.match(row, rec) is None


def test_h2_report_by_variant_and_one_item_answers():
    qs = {f"H2-00{i}": {"template": "H2", "answer_type": "ids", "gold": [1, 2, 3], "variant": i % 3,
                        "alt_golds": {"exclusive": [1]}, "alt_differs": {"exclusive": True}} for i in range(1, 5)}
    rows = [_set_row("H2-001", "wrong", [2]), _set_row("H2-002", "correct", [1, 2, 3]),
            _set_row("H2-003", "wrong", [1]), _set_row("H2-004", "wrong", [9, 8])]
    res = amb.analyse(rows, qs)
    assert res["h2_by_variant"] == {"0": {"silent": 1}, "1": {"silent": 2}, "2": {"correct": 1}}
    assert res["h2_one_item_answers_by_variant"] == {"0": 1, "1": 1}


def test_main_writes_the_report_and_refuses_a_repeated_file(tmp_path):
    qf = tmp_path / "q.jsonl"
    qf.write_text(json.dumps({"question_id": "H2-001", "template": "H2", "answer_type": "ids", "gold": [1, 2],
                              "variant": 0, "alt_golds": {"exclusive": [1]}, "alt_differs": {"exclusive": True}}) + "\n")
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"meta": {}, "rows": [_set_row("H2-001", "wrong", [1])]}))
    out = tmp_path / "a.json"
    assert amb.main([str(f), "--questions", str(qf), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["files"][str(f)]["ambiguity"][0]["reading"] == "exclusive"
    assert amb.main([str(f), str(f), "--questions", str(qf), "--out", str(out)]) == amb.EXIT_INPUT


# ---------------------------------------------------------------- report-only native check

class _Stores:
    def __init__(self, path):
        self.path = path

    def executor(self):
        return Executor({s: self._client(s) for s in (Store.GRAPH, Store.SQL, Store.DOC)})

    def _client(self, store):
        outer = self

        class C:
            def fetch(self, step, query, binds, limit):
                db = union.open_union(outer.path)
                try:
                    ids = sorted(self._ids(db, query, binds))
                    return FetchResult(ids[:limit], exhausted=len(ids) <= limit)
                finally:
                    db.close()

            def _ids(self, db, q, binds):
                bound = set((binds or {}).get("a") or ())
                if store is Store.GRAPH:
                    if "ANSWERED" in q:
                        return {u for u, a in db.execute("SELECT user_id, answer_id FROM v_answered") if a in bound}
                    if "WHERE u.id IN $a" in q:
                        return {x for u, x in db.execute("SELECT user_id, question_id FROM v_asked") if u in bound}
                    raise AssertionError(q)
                if store is Store.SQL:
                    if "FROM badges" in q:
                        name = re.search(r"name = '((?:[^']|'')*)'", q).group(1).replace("''", "'")
                        cut = re.search(r"MIN\(date\) < '([^']+)'", q)
                        rows = db.execute("SELECT user_id, MIN(date) FROM badges WHERE name = ? GROUP BY user_id",
                                          (name,))
                        if cut is None:
                            return {u for u, _ in rows}
                        lim = datetime.fromisoformat(cut.group(1))
                        return {u for u, d in rows if datetime.fromisoformat(d) < lim}
                    if "EXTRACT(YEAR" in q:
                        y = int(re.search(r"creation_date\) = (\d+)", q).group(1))
                        return {i for i, d in db.execute("SELECT id, creation_date FROM v_questions") if int(d[:4]) == y}
                    if "reputation <" in q:
                        n = int(re.search(r"< (\d+)", q).group(1))
                        return {u for u, r in db.execute("SELECT id, reputation FROM v_users") if r < n}
                    raise AssertionError(q)
                clause = json.loads(q)["query"]["bool"]["filter"][1]
                bodies = db.execute("SELECT id, body FROM posts WHERE post_type_id = 2 AND body <> ''")
                if "wildcard" in clause:
                    w = clause["wildcard"]["body"]["value"].strip("*")
                    return {a for a, b in bodies if any(w in t for t in union.tokens(b))}
                w = clause["match"]["body"]["query"]
                return {a for a, b in bodies if w in union.tokens(b)}
        return C()


def test_native_check_of_alternatives_is_report_only(db, path):
    recs, _ = gen(db, [fc.H1, fc.H3], 4)
    assert {r["template"] for r in recs} == {"H1", "H3"}
    ex = _Stores(path).executor()
    outs = validate(recs, ex)
    for r, o in zip(recs, outs):
        assert o.status == "match", (r["question_id"], o)
        want = {"H1": {"awarded_before_year", "awarded_by_end_of_year"}, "H3": {"substring"}}[r["template"]]
        assert o.alt == {k: "match" for k in want}, (r["question_id"], o.alt)
    bad = json.loads(json.dumps(recs[0]))
    name = sorted(o for o in outs[0].alt)[0]
    g = bad["alt_golds"][name]
    if isinstance(g, dict):
        g["set"] = g["set"] + [10 ** 9]
    else:
        bad["alt_golds"][name] = g + [10 ** 9]
    o = validate([bad], ex)[0]
    assert o.status == "match" and o.alt[name].startswith("mismatch: missing 1")


def test_set_digest_is_the_runs_answer_digest():
    assert amb._set_digest([3, 1, 2]) == {k: v for k, v in answer_digest(Answer("ids", [1, 2, 3])).items()
                                          if k in ("type", "size", "sha1")}
    assert alt_golds({"gold_exclusive": [1], "alt_golds": {"x": [2]}}) == {"x": [2], "exclusive": [1]}
