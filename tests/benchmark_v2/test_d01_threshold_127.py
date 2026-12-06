"""Batch 127 (decision of 2026-12-06): D01 and D01E reject a candidate whose threshold removes nothing from the answer.

D01 asks for the askers of a tag with reputation at least R. Its answer without the threshold is the graph sub-result
(every asker of the tag), whose size the gold records in ``Gold.intermediates["graph"]``. If every asker already has
reputation R or more, a neutralised bind (OR TRUE) still gives the right answer, so the rule requires the answer to
be strictly smaller than the graph sub-result, as ``condition_step`` does for S1, H3 and H4.

For D01E the rule is implied by the N1 cell conditions (final: every sub-result non-empty; intermediate: the graph side
within (T, H]), so the check there can only be seen with ``_check_n1`` switched off.
"""
import dataclasses

from benchmark_v2 import catalogue_d, catalogue_n1, questions
from tests.benchmark_v2.test_questions import world  # noqa: F401  (fixture)

G = questions.Gold
T, H = 200, 10_000
VACUOUS = "the threshold removes nothing from the answer"


def _chk(t, g, params=None):
    return questions.check_gold(t, params or {}, g, t_ind=T, h_cap=H)


def test_the_two_templates_carry_the_rule_and_no_other_template_does():
    assert catalogue_d.D01.condition_store == "graph"
    d01e = next(t for t in catalogue_n1.TEMPLATES if t.id == "D01E")
    assert d01e.condition_store == "graph"
    others = [t.id for t in questions.all_templates() if t.condition_store and t.id not in ("D01", "D01E")]
    assert others == []
    assert questions.GENERATOR_VERSION == "2.8"


def test_d01_rejects_an_answer_equal_to_the_graph_sub_result():
    users = list(range(1, 31))
    assert _chk(catalogue_d.D01, G(users, {"graph": 30, "sql": 5_000})) == VACUOUS


def test_d01_accepts_an_answer_one_smaller_than_the_graph_sub_result():
    users = list(range(1, 30))
    assert _chk(catalogue_d.D01, G(users, {"graph": 30, "sql": 5_000})) is None


def test_d01_rejects_a_gold_without_the_graph_size():
    why = _chk(catalogue_d.D01, G([1, 2], {"sql": 5_000}, bound={"a": 5}, independent=False))
    assert why == "the answer without the threshold (the graph sub-result) is not recorded"


def test_the_class_d_rules_come_first():
    # every sub-result within T: the class P reason, not the threshold reason
    assert "class P" in _chk(catalogue_d.D01, G([1, 2], {"graph": 2, "sql": 150}))


def test_d01e_routes_through_the_rule_after_the_n1_checks(monkeypatch):
    d01e = next(t for t in catalogue_n1.TEMPLATES if t.id == "D01E")
    final = {"stratum": questions.N1_FINAL}
    assert _chk(d01e, G([], {"graph": 300, "sql": 5_000}), final) is None
    assert "a sub-result is empty" in _chk(d01e, G([], {"graph": 0, "sql": 5_000}), final)
    monkeypatch.setattr(questions, "_check_n1", lambda *a, **k: None)
    assert _chk(d01e, G([], {"graph": 0, "sql": 5_000}), final) == VACUOUS


def test_without_the_field_d01_would_accept_the_vacuous_case():
    plain = dataclasses.replace(catalogue_d.D01, condition_store=None)
    assert _chk(plain, G(list(range(1, 31)), {"graph": 30, "sql": 5_000})) is None


def test_generated_d01_records_have_a_threshold_that_removes_something(world):
    _, db, _ = world
    records, reports = questions.build_records([catalogue_d.D01], db, seed=11, per_template=4,
                                               t_independent=10, h_cap=40)
    got = [r for r in records if r["template"] == "D01"]
    assert got
    ctx = questions.Ctx(db, 11, 10, 40)
    for r in got:
        g = catalogue_d.d01_gold(ctx, r["params"])
        assert len(g.value) < g.intermediates["graph"], r["question_id"]
    rep = next(x for x in reports if x.template == "D01")
    assert rep.rejected.get(VACUOUS, 0) >= 1, rep.rejected      # the synthetic world has vacuous candidates


def test_the_generator_report_shows_the_rejected_count():
    rep = questions.Report("D01", candidates=12, accepted=4, rejected={VACUOUS: 7}, sizes=[1, 2, 3, 4])
    text = questions.render_report([rep], 4)
    assert f"'{VACUOUS}': 7" in text
