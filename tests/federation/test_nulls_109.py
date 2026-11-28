"""Batch 109: the executor drops null identifiers from set steps and counts them per step (decision of 2026-11-28).

A correct OPTIONAL MATCH or outer join returns a null row when nothing matches. Kept in a set, the null made a correct
answer wrong, was counted by the containment counter (C5) as an identifier outside the bound set, and, next to a real
identifier, broke the sorting of the answer (a crash). Ranked and scalar steps are not filtered.
"""
from heterorag.federation import Executor, Guarantee, Op, Plan, Status, Step, Store
from heterorag.federation.guarantee import Kind
from tests.federation.test_executor import Fake, bound, retrieve, run, table


def _one(rows, kind=Kind.SET, entity="user"):
    extra = {"k": 3} if kind is Kind.RANKED else {}
    plan = Plan((Step("s1", Op.RETRIEVE, Store.GRAPH, None, "q", output=entity, kind=kind, **extra),))
    return run(plan, {Store.GRAPH: Fake(table({"s1": rows}))})


def test_null_dropped_from_an_unbound_set_step_and_counted():
    r = _one([3, None, 1])
    rec = r.records["s1"]
    assert rec.value == frozenset({1, 3}) and rec.nulls_dropped == 1 and rec.rows_read == 3
    assert r.answer.exact and r.answer.value == [1, 3]                 # before: a crash sorting [None, 1, 3]
    assert rec.to_dict()["nulls_dropped"] == 1 and rec.to_dict()["value_size"] == 2


def test_only_a_null_is_an_exact_empty_answer():
    r = _one([None])
    assert r.records["s1"].value == frozenset() and r.records["s1"].nulls_dropped == 1
    assert r.answer.exact and r.answer.value == []                     # before: [None], scored wrong


def test_no_null_counts_zero():
    r = _one([1, 2])
    assert r.records["s1"].nulls_dropped == 0 and r.records["s1"].to_dict()["nulls_dropped"] == 0


def test_null_dropped_in_a_batched_bound_step_and_counted_over_batches():
    plan = Plan((retrieve("s1", Store.SQL, "user"), bound("s2", Store.GRAPH, "s1", "user", entity="user")))
    clients = {Store.SQL: Fake(table({"s1": [1, 2, 3, 4, 5]})), Store.GRAPH: Fake(table({"s2": [2, None]}))}
    r = Executor(clients, batch_size=2).run(plan, {"s1": "A", "s2": "B"})
    s2 = r.records["s2"]
    assert s2.batches == 3 and s2.nulls_dropped == 3                   # one null per batch call
    assert s2.value == frozenset({2}) and s2.status is Status.COMPLETE
    assert r.answer.exact and r.answer.value == [2]


def test_a_null_is_not_counted_outside_the_bound_set_and_does_not_fail_c5():
    plan = Plan((retrieve("s1", Store.GRAPH, "user"), bound("s2", Store.SQL, "s1", "user", entity="user")))
    clients = {Store.GRAPH: Fake(table({"s1": [1, 2]})), Store.SQL: Fake(table({"s2": [1, None]}))}
    for contain in (False, True):
        r = Executor(clients, containment=contain).run(plan, {"s1": "A", "s2": "B"})
        s2 = r.records["s2"]
        assert s2.outside_bound == 0 and s2.nulls_dropped == 1 and s2.guarantee is not Guarantee.NONE
        assert r.answer.value == [1]


def test_a_real_identifier_outside_the_bound_set_is_still_counted():
    plan = Plan((retrieve("s1", Store.GRAPH, "user"), bound("s2", Store.SQL, "s1", "user", entity="user")))
    clients = {Store.GRAPH: Fake(table({"s1": [1, 2]})), Store.SQL: Fake(table({"s2": [1, 9, None]}))}
    s2 = Executor(clients, containment=True).run(plan, {"s1": "A", "s2": "B"}).records["s2"]
    assert s2.outside_bound == 1 and s2.status is Status.FAILED and s2.nulls_dropped == 1
    assert s2.to_dict()["nulls_dropped"] == 1                          # kept on the failed record


def test_ranked_step_is_not_filtered():
    rec = _one([2, None, 1], kind=Kind.RANKED).records["s1"]
    assert rec.value == (2, None, 1) and rec.nulls_dropped == 0


def test_an_interrupted_read_of_only_nulls_is_a_failure_not_a_partial_answer():
    plan = Plan((Step("s1", Op.RETRIEVE, Store.GRAPH, None, "q", output="user", kind=Kind.SET),))
    g = Fake(table({"s1": [None, None, 4]}), fault=lambda n, step, binds: ("partial", 2))
    rec = run(plan, {Store.GRAPH: g}).records["s1"]
    assert rec.status is Status.FAILED and rec.value is None and rec.nulls_dropped == 2
