"""D05 substring audit (decision D3 of 2026-11-29): readings, item classes, verdicts, answers of both systems,
refusals."""
import json

import pytest

from benchmark_v2 import substring_audit as sa
from benchmark_v2.run_slice import answer_digest
from heterorag.federation.answer import Answer

TITLES = {1: "Symmetric matrix inverse", 2: "A symmetric test", 3: "Plots for asymmetric data",
          4: "Symmetrical shapes", 5: "Symmetry of the kernel", 6: "Unrelated title", 7: "symmetric but untagged",
          8: "non-symmetric case"}
TAGGED = {"stats": {1, 2, 3, 4, 5, 6, 8}}


class FakeDB:
    def execute(self, sql, args=()):
        if "v_question_docs" in sql:
            return list(TITLES.items())
        if "v_tagged" in sql:
            return [(q,) for q in sorted(TAGGED.get(args[0], ()))]
        raise AssertionError(sql)


@pytest.fixture
def oracle():
    return sa.Oracle(FakeDB())


def rec(qid="CP1B-D05-001", gold=(1, 2, 8), template="D05"):
    return {"question_id": qid, "template": template, "answer_type": "ids", "gold": list(gold),
            "params": {"tag": "stats", "word": "symmetric"}, "split": "dev"}


def prow(qid, items, outcome="wrong"):
    return {"question_id": qid, "template": "D05", "outcome": outcome, "plan": {},
            "answer_digest": answer_digest(Answer("ids", list(items)))}


def test_the_two_readings_and_the_classes_of_an_extra_item(oracle):
    tok, raw = oracle.readings("stats", "symmetric")
    assert tok == {1, 2, 3, 4, 8} and raw == tok                         # "non-symmetric" splits into two tokens
    assert [oracle.item_class(q, "stats", "symmetric") for q in (4, 3, 5, 6, 7)] == \
        ["prefix", "infix", "inflection", "other", "not tagged"]


@pytest.mark.parametrize("items,verdict", [
    ((1, 2, 3, 4, 8), "equals token-substring gold"),
    ((1, 2, 3, 8), "between gold and substring gold"),
    ((1, 2, 5, 8), "inflection only"),
    ((1, 2, 3, 5, 8), "inflection only"),
    ((1, 2, 6, 8), "other"),
    ((1, 3, 4), "other"),                                                # an item of the gold is missing
])
def test_each_row_gets_one_verdict(oracle, items, verdict):
    assert sa.audit_row(prow("CP1B-D05-001", items), rec(), oracle)["verdict"] == verdict


def test_correct_and_abstained_rows_are_not_audited_and_a_cut_answer_is_not_guessed(oracle):
    assert sa.audit_row(prow("CP1B-D05-001", (1, 2, 8), "correct"), rec(), oracle) is None
    ab_row = {"question_id": "CP1B-D05-001", "outcome": "abstain_unexpected", "plan": {},
              "answer_digest": {"type": "abstain", "reason": "x"}}
    assert sa.audit_row(ab_row, rec(), oracle) is None
    big = prow("CP1B-D05-001", range(100, 130))                          # 30 items, the digest keeps 20
    assert sa.audit_row(big, rec(), oracle)["verdict"] == "not readable in full"


def test_an_older_agent_row_is_read_back_from_its_final_answer_call(oracle):
    call = {"tool": "final_answer", "input": json.dumps({"kind": "set", "values": ["1", 2, 3, 4, 8, 2]})}
    row = {"question_id": "CP1B-D05-001", "arm": "python", "outcome": "wrong", "stop": "answered",
           "transcript": [{"tool": "es", "input": "{}"}, call]}
    a = sa.audit_row(row, rec(), oracle)
    assert a["verdict"] == "equals token-substring gold" and a["outcome"] == "wrong"
    cut = {**row, "transcript": [{"tool": "final_answer", "input": '{"kind": "set", "values": [1, 2, 3'}]}
    assert sa.audit_row(cut, rec(), oracle)["verdict"] == "not readable in full"


def test_a_d05e_case_with_an_empty_gold_is_audited(oracle):
    r = rec("N1-D05E-001", gold=(), template="D05E")
    assert sa.audit_row(prow(r["question_id"], (1, 2, 3, 4, 8)), r, oracle)["verdict"] == "equals token-substring gold"


def write(tmp_path, name, meta, rows):
    p = tmp_path / name
    p.write_text(json.dumps({"meta": meta, "rows": rows}))
    return str(p)


def test_the_audit_reads_each_file_with_its_own_questions_file_and_counts_per_system(tmp_path, oracle):
    qf = tmp_path / "q.jsonl"
    qf.write_text("\n".join(json.dumps(r) for r in (rec(), rec("CP1B-D05-002"), {**rec("CP1B-D01-001"), "template": "D01"})))
    f = write(tmp_path, "p.json", {"planner_model": "claude-haiku-5-5", "questions_file": str(qf)},
              [prow("CP1B-D05-001", (1, 2, 3, 4, 8)), prow("CP1B-D05-002", (1, 2, 8), "correct"),
               prow("CP1B-D01-001", (9,))])
    res = sa.audit([f], oracle)
    assert res["by_system"]["claude-haiku-5-5 pipeline"]["rows"] == 2
    assert res["files"][f]["verdicts"]["equals token-substring gold"] == 1 and res["files"][f]["correct"] == 1
    assert res["definitions"] == {"records": 2, "token and raw readings differ": 0, "token reading differs from gold": 2}


def test_refusals_and_out_is_never_overwritten(tmp_path, capsys):
    f = write(tmp_path, "p.json", {"planner_model": "m"}, [])
    with pytest.raises(sa.InputError, match="names no questions file"):
        sa.load(f)
    g = write(tmp_path, "g.json", {"planner_model": "m", "questions_file": str(tmp_path / "missing.jsonl")}, [])
    with pytest.raises(sa.InputError, match="not found"):
        sa.load_questions(sa.load(g)[0]["questions_file"])
    out = tmp_path / "out.json"
    out.write_text("keep")
    assert sa.main([f, "--oracle", "x", "--out", str(out)]) == sa.EXIT_INPUT
    assert out.read_text() == "keep" and "never overwritten" in capsys.readouterr().err


def test_runs_that_differ_in_policy_sampling_or_translator_are_not_pooled():
    assert sa.system_of({"planner_model": "m"}) == "m pipeline"
    assert sa.system_of({"planner_model": "m", "translator_model": "m", "bind_policy": "none"}) == "m pipeline [bind_policy none]"
    assert sa.system_of({"planner_model": "m", "ollama_sampling": "zero", "ollama_think": "false"}) == \
        "m pipeline [ollama_sampling zero, ollama_think false]"
    assert sa.system_of({"planner_model": "h", "translator_model": "s"}) == "h pipeline (translator s)"
    assert sa.system_of({"model": "m", "arm": "python"}) == "m agent python"
