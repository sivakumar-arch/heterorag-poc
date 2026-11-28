"""Batch 109: re-score of recorded rows after the null fix (``benchmark_v2.null_replay``), on fake stores."""
import json

import pytest

from benchmark_v2 import null_replay as nr
from heterorag.federation import Op, Plan, Step, Store
from tests.federation.test_executor import Fake, bound, retrieve, table

ONE = Plan((retrieve("s1", Store.GRAPH, "user"),))
TWO = Plan((retrieve("s1", Store.GRAPH, "user"), bound("s2", Store.SQL, "s1", "user", entity="user")))
# the null of s2 is removed by the intersection: the answer was right, but C5 counted the null (the OPTIONAL MATCH case)
THREE = Plan(TWO.steps + (Step("s3", Op.INTERSECT, inputs=("s1", "s2"), output="user"),))
# a real identifier outside the bound set (t2 returns 9): recorded with the checks off, so it is counted, not acted on
OUT = Plan((retrieve("t1", Store.GRAPH, "user"), bound("t2", Store.SQL, "t1", "user", entity="user")))


def _row(qid, plan, outcome, steps, queries=None, **kw):
    q = queries if queries is not None else {s.id: f"Q {s.id}" for s in plan.steps}
    return {"question_id": qid, "outcome": outcome, "plan": plan.to_dict(), "queries": q,
            "step_records": steps, "semantic_checks": False, **kw}


def _q(qid, gold, split="dev"):
    return {"question_id": qid, "answer_type": "ids", "gold": gold, "split": split}


CLIENTS = {Store.GRAPH: Fake(table({"s1": [1, 2], "t1": [1, 2]})), Store.SQL: Fake(table({"s2": [1, None], "t2": [1, 9]}))}


def test_rows_classified_and_changes_listed():
    rows = [
        # recorded wrong because the null made the answer [1, None]; the fix makes it correct and C5 falls to 0
        _row("A", TWO, "wrong", [{"step": "s1", "outside_bound": None, "value_size": 2},
                                 {"step": "s2", "outside_bound": 1, "value_size": 2}]),
        # unchanged: a one-step plan with no null
        _row("B", ONE, "correct", [{"step": "s1", "outside_bound": None, "value_size": 2}]),
        # recorded correct, but the store now answers differently and no null is involved: a replay difference
        _row("C", ONE, "correct", [{"step": "s1", "outside_bound": None, "value_size": 2}]),
        {"question_id": "D", "outcome": "abstain_unexpected",
         "reason": "crash: TypeError: '<' not supported between instances of 'int' and 'NoneType'"},
        {"question_id": "E", "outcome": "abstain_unexpected", "plan": None, "queries": {}, "step_records": []},
        _row("F", TWO, "abstain_unexpected", [{"step": "s1"}], queries={"s1": "Q", "s2": " "}),
        _row("G", THREE, "correct", [{"step": "s1", "outside_bound": None, "value_size": 2},
                                     {"step": "s2", "outside_bound": 1, "value_size": 2},
                                     {"step": "s3", "outside_bound": None, "value_size": 1}]),
        _row("H", OUT, "wrong", [{"step": "t1", "outside_bound": None, "value_size": 2},
                                 {"step": "t2", "outside_bound": 1, "value_size": 2}]),
    ]
    qs = {"A": _q("A", [1]), "B": _q("B", [1, 2]), "C": _q("C", [5]), "D": _q("D", [1]), "E": _q("E", [1]),
          "F": _q("F", [1]), "G": _q("G", [1]), "H": _q("H", [1])}
    res = nr.replay_file(rows, qs, CLIENTS, 10_000)
    assert res["status"] == {"replayed": 5, "crash": 1, "not executed": 1, "step without a query": 1}
    assert res["rows_with_nulls"] == 2
    a, g = res["changed"]
    assert g["question_id"] == "G" and g["outcome"] == ["correct", "correct"] and g["c5"] == [1, 0]
    assert a["question_id"] == "A" and a["outcome"] == ["wrong", "correct"] and a["c5"] == [1, 0]
    assert a["nulls_dropped"] == 1 and [s["step"] for s in a["steps"]] == ["s2"]
    assert [x["question_id"] for x in res["changed_without_null"]] == ["C"]
    assert [x["question_id"] for x in res["crash_null"]] == ["D"]


def test_main_writes_report_and_exit_status(tmp_path):
    rows = [_row("A", TWO, "wrong", [{"step": "s1", "outside_bound": None, "value_size": 2},
                                     {"step": "s2", "outside_bound": 1, "value_size": 2}])]
    f = tmp_path / "t0_x.json"
    f.write_text(json.dumps({"meta": {"cap": 10_000}, "rows": rows}))
    qf = tmp_path / "q.jsonl"
    qf.write_text(json.dumps(_q("A", [1])) + "\n")
    out = tmp_path / "r.json"
    assert nr.main([str(f), "--questions", str(qf), "--out", str(out)], clients=CLIENTS) == nr.EXIT_CHANGED
    rep = json.loads(out.read_text())
    assert rep["files"][str(f)]["changed"][0]["outcome"] == ["wrong", "correct"]
    rows[0]["outcome"], rows[0]["step_records"][1]["outside_bound"] = "correct", 0
    f.write_text(json.dumps({"meta": {}, "rows": rows}))
    assert nr.main([str(f), "--questions", str(qf), "--out", str(out)], clients=CLIENTS) == 0


def test_test_split_and_repeated_files_refused_before_any_store(tmp_path):
    f = tmp_path / "t0_x.json"
    f.write_text(json.dumps({"meta": {}, "rows": []}))
    qf = tmp_path / "q.jsonl"
    qf.write_text(json.dumps(_q("A", [1], split="test")) + "\n")
    out = tmp_path / "r.json"

    class Boom(dict):
        def get(self, *a):
            raise AssertionError("a store was touched")
    assert nr.main([str(f), "--questions", str(qf), "--out", str(out)], clients=Boom()) == nr.EXIT_INPUT
    qf.write_text(json.dumps(_q("A", [1])) + "\n")
    assert nr.main([str(f), str(f), "--questions", str(qf), "--out", str(out)], clients=Boom()) == nr.EXIT_INPUT
    assert not out.exists()


def test_unknown_question_id_refused(tmp_path):
    f = tmp_path / "t0_x.json"
    f.write_text(json.dumps({"meta": {}, "rows": [{"question_id": "Z"}]}))
    qf = tmp_path / "q.jsonl"
    qf.write_text(json.dumps(_q("A", [1])) + "\n")
    assert nr.main([str(f), "--questions", str(qf), "--out", str(tmp_path / "r.json")], clients={}) == nr.EXIT_INPUT
