"""The agent's own scorer (``agent_baseline.score``) against the pipeline's (``run_slice.classify``, applied to the
agent's answer through ``agent_baseline.classify_as_pipeline``) on the same toy answers (build item 6).

They agree on every case below except two, which are stated here on purpose:

1. A set answer that repeats an item. ``score`` requires the list to have no repeat, so [1, 2, 2] against the gold
   {1, 2} is wrong; ``classify`` compares sets, so it is correct. ``agent_compare`` scores both systems with
   ``classify`` and reports ``score``'s outcome beside it (decision of 2026-11-29: the repeat is not a semantic error).
2. A number within 1e-9 of the gold. ``score`` accepts it; ``classify`` requires equality.

No answer is ``no_answer`` under ``score`` and ``abstain_unexpected`` under ``classify``; both are abstentions.
Neither scorer is changed by this test."""
import pytest

from benchmark_v2 import agent_baseline as ab
from benchmark_v2.agent_baseline import AgentResult
from benchmark_v2.repeat_summary import group


def res(kind="set", values=(), number=None, stop="answered"):
    return AgentResult(kind=kind, values=list(values), number=number, stop=stop)


def rec(answer_type, gold):
    return {"answer_type": answer_type, "gold": gold}


AGREE = [
    ("exact set", rec("ids", [1, 2, 3]), res(values=[3, 1, 2]), "correct"),
    ("ids written as text", rec("ids", [1, 2, 3]), res(values=["1", " 2", "3"]), "correct"),
    ("superset", rec("ids", [1, 2]), res(values=[1, 2, 3]), "wrong"),
    ("subset", rec("ids", [1, 2]), res(values=[1]), "wrong"),
    ("N1: empty against empty", rec("ids", []), res(values=[]), "correct"),
    ("N1: one id against empty", rec("ids", []), res(values=[5]), "wrong"),
    ("empty against a non-empty gold", rec("ids", [5]), res(values=[]), "wrong"),
    ("number", rec("scalar", 7), res("number", number=7), "correct"),
    ("number as float", rec("scalar", 7), res("number", number=7.0), "correct"),
    ("number zero", rec("scalar", 0), res("number", number=0), "correct"),
    ("wrong number", rec("scalar", 7), res("number", number=8), "wrong"),
    ("set for a number", rec("scalar", 7), res(values=[7]), "wrong"),
    ("number for a set", rec("ids", [7]), res("number", number=7), "wrong"),
    ("number missing", rec("scalar", 7), res("number", number=None), "wrong"),
    ("unknown kind", rec("ids", [7]), res("list", values=[7]), "wrong"),
    ("ranked in order", rec("ranked", [3, 1, 2]), res("ranked", [3, 1, 2]), "correct"),
    ("ranked out of order", rec("ranked", [3, 1, 2]), res("ranked", [1, 2, 3]), "wrong"),
    ("set kind for a ranked question, in order", rec("ranked", [3, 1]), res("set", [3, 1]), "correct"),
    ("abstention", rec("ids", [1]), res("abstain"), "abstain_unexpected"),
]


@pytest.mark.parametrize("name,r,a,want", AGREE, ids=[x[0] for x in AGREE])
def test_the_two_scorers_agree(name, r, a, want):
    assert ab.score(r, a)["outcome"] == want
    assert ab.classify_as_pipeline(r, a) == want


def test_difference_1_a_repeated_item_is_wrong_for_the_agent_scorer_and_correct_under_set_semantics():
    r, a = rec("ids", [1, 2]), res(values=[1, 2, 2])
    assert ab.score(r, a)["outcome"] == "wrong" and ab.classify_as_pipeline(r, a) == "correct"


def test_difference_2_a_number_within_1e_9_is_correct_for_the_agent_scorer_only():
    r, a = rec("scalar", 2), res("number", number=2 + 5e-10)
    assert ab.score(r, a)["outcome"] == "correct" and ab.classify_as_pipeline(r, a) == "wrong"


def test_no_answer_is_an_abstention_under_both():
    r, a = rec("ids", [1]), res(None, stop="max_turns")
    s, c = ab.score(r, a)["outcome"], ab.classify_as_pipeline(r, a)
    assert (s, c) == ("no_answer", "abstain_unexpected") and group(s) == group(c) == "abstained"
