"""
heterorag/federation/executor.py
================================
DAG executor with dependent (bind) execution, batching, fetch-until-exhausted, a hard cap,
per-step records and guarantee propagation (Interface Specification v2.1, section 6).

The executor does not know how to talk to a database. It talks to a ``StoreClient`` per store,
which runs one native query and reports honestly whether it read everything. The real clients
(PostgreSQL, Neo4j, Elasticsearch) implement this protocol; tests use in-memory fakes.

Bound identifiers are passed to the client as parameters by this code. They never pass through
any language model (decision D16).
"""

from __future__ import annotations

import hashlib

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

from . import guarantee as G
from .answer import Answer, emit
from .guarantee import Guarantee, Kind, Status
from .llm_config import semantic_checks_enabled
from .plan import Op, Plan, PlanError, Step, Store, containment_applies

DEFAULT_BATCH = 1000
DEFAULT_CAP = 10_000


def logical_bytes(values) -> int:
    """Size of a list of identifiers or scalars as compact JSON text. One measure for every store, so that the
    volume moved by different stores, and by a centralised baseline counted the same way, is comparable. It is the
    payload of the values, not the bytes on the wire (headers, hit envelopes and driver framing are not counted)."""
    try:
        return len(json.dumps(list(values), default=str, separators=(",", ":")))
    except (TypeError, ValueError):
        return 0


@dataclass
class FetchResult:
    """What a store client returns for one native query."""
    values: list                      # keys (set, ranked) or a one-element list (scalar)
    exhausted: bool = True            # False when more rows existed beyond ``limit``
    error: str | None = None          # set when reading stopped early because of an error
    bytes: int = 0                    # not used: the executor measures the values itself (``logical_bytes``)


@dataclass(frozen=True)
class Estimate:
    """How many rows an unbound step would return, as far as the store can tell cheaply.

    basis: "count"   the exact number of rows (a bounded count finished within its limit)
           "lower"   at least ``n`` rows: the bounded count stopped at its limit
           "planner" the store's own planner estimate (a fallback; can be far off)"""
    n: int
    basis: str = "count"
    ms: float = 0.0
    why: str = ""             # why a more exact way failed (empty when the first way worked)

    @property
    def exceeds(self) -> bool:
        return self.basis == "lower"


class StoreClient(Protocol):
    def fetch(self, step: Step, query: str, binds: Mapping[str, Sequence],
              limit: int) -> FetchResult:
        """Run ``query`` and return at most ``limit`` values. Raise on connection errors."""

    # Optional, used by the bind planner (``bindplan``): ``estimate(step, query, limit) ->
    # Estimate | None`` counts the rows of an unbound set query cheaply (bounded by ``limit``),
    # or returns None when the store cannot say.


@dataclass
class StepRecord:
    step_id: str
    status: Status
    guarantee: Guarantee
    value: Any = None                 # frozenset (set), tuple (ranked), number (scalar), or None
    rows_read: int = 0
    calls: int = 0
    batches: int = 0
    failed_batches: int = 0
    bytes: int = 0                    # logical bytes of the values returned by the store (``logical_bytes``)
    wall_ms: float = 0.0
    error: str | None = None
    premise_failed: bool = False
    bytes_out: int = 0                # logical bytes of the bound identifiers sent to the store (bound steps only)
    cap_hit: bool = False             # reading stopped at the hard cap H although the store had more rows
    outside_bound: int | None = None  # same-entity bind: ids returned that are not in the bound set (None: not applicable)
                                      # Counted for every same-entity bound set step, in or out of the C5 scope (Batch 99)
    bind_origin: str | None = None    # who wrote the step's bind: "planner" or "policy" (None: no bind); Batch 99
    nulls_dropped: int = 0            # null values returned by the store for a set step and not kept (Batch 109)

    def to_dict(self) -> dict[str, Any]:
        v = self.value
        if isinstance(v, (set, frozenset)):
            v = sorted(v)
        elif isinstance(v, tuple):
            v = list(v)
        return {
            "step": self.step_id, "status": self.status.value, "guarantee": self.guarantee.value,
            "value_size": (len(v) if isinstance(v, list) else None),
            "value_hash": (id_hash(v) if isinstance(v, list) else None), "rows_read": self.rows_read,
            "calls": self.calls, "batches": self.batches, "failed_batches": self.failed_batches,
            "bytes": self.bytes, "bytes_out": self.bytes_out, "cap_hit": self.cap_hit,
            "wall_ms": round(self.wall_ms, 3), "error": self.error,
            "premise_failed": self.premise_failed, "outside_bound": self.outside_bound,
            "bind_origin": self.bind_origin, "nulls_dropped": self.nulls_dropped,
        }


def id_hash(ids) -> str:
    """Hash of a step's identifier set (Batch 103): sha256 of the sorted string forms joined by newlines, first 16 hex
    digits. ``benchmark_v2.questions.id_hash`` computes the same hash for the oracle's step sets (the generator does
    not import this package); a test asserts that the two agree. Record only: nothing in the run reads it."""
    return hashlib.sha256("\n".join(sorted(str(x).strip() for x in ids)).encode()).hexdigest()[:16]


@dataclass
class RunRecord:
    records: dict[str, StepRecord]
    answer: Answer
    wall_ms: float

    def totals(self) -> dict[str, float]:
        rs = self.records.values()
        return {"rows_read": sum(r.rows_read for r in rs), "calls": sum(r.calls for r in rs),
                "batches": sum(r.batches for r in rs), "bytes": sum(r.bytes for r in rs),
                "bytes_out": sum(r.bytes_out for r in rs), "cap_hits": sum(r.cap_hit for r in rs),
                "wall_ms": self.wall_ms}


class Executor:
    def __init__(self, clients: Mapping[Store, StoreClient], *, batch_size: int = DEFAULT_BATCH,
                 cap: int = DEFAULT_CAP, retries: int = 1, max_workers: int = 8,
                 containment: bool | None = None, step_cap: Callable[[Step], int] | None = None):
        if batch_size < 1 or cap < 1:
            raise ValueError("batch_size and cap must be positive")
        self._clients = dict(clients)
        self._batch = batch_size
        self._cap = cap
        # Batch 105b: an optional cap per step (the benchmark validator caps each step at the size of its output
        # entity's table in the oracle). Without it every step has the cap ``cap``, as before.
        self._step_cap = step_cap
        self._retries = retries
        self._workers = max_workers
        # C5 containment: with the flag on, a bound step in the C5 scope (``plan.containment_applies``) that returns
        # an id outside its bound set fails (its guarantee becomes NONE and the answer abstains). With the flag off,
        # and for same-entity steps outside the scope, the ids outside the bound set are only counted.
        self._contain = semantic_checks_enabled() if containment is None else containment

    # ------------------------------------------------------------------ public

    @property
    def cap(self) -> int:
        return self._cap

    @property
    def clients(self) -> dict:
        """The store clients, by store (Batch 107: the C6 positive control runs on them)."""
        return dict(self._clients)

    def cap_for(self, step: Step) -> int:
        """The row cap of one retrieve step: ``step_cap(step)`` when given, else the executor's cap."""
        if self._step_cap is None:
            return self._cap
        n = int(self._step_cap(step))
        if n < 1:
            raise ValueError(f"the cap of step {step.id} must be positive")
        return n

    @property
    def batch_size(self) -> int:
        return self._batch

    def probe(self, plan: Plan, queries: Mapping[str, str]) -> tuple[dict[str, Estimate], float]:
        """Estimate the size of every unbound set retrieve step that has a query, in parallel.
        A store that cannot estimate, or fails, simply yields no entry: the bind planner then keeps
        that step independent. Returns the estimates and the wall time of the probes in ms."""
        t0 = time.perf_counter()
        todo = [s for s in plan.steps if s.op is Op.RETRIEVE and s.bind is None and s.kind is Kind.SET
                and queries.get(s.id) and getattr(self._clients.get(s.store), "estimate", None)]

        def one(s: Step):
            try:
                return s.id, self._clients[s.store].estimate(s, queries[s.id], self._cap)
            except Exception:
                return s.id, None

        out: dict[str, Estimate] = {}
        if todo:
            with ThreadPoolExecutor(max_workers=min(self._workers, len(todo))) as pool:
                for sid, est in pool.map(one, todo):
                    if est is not None:
                        out[sid] = est
        return out, (time.perf_counter() - t0) * 1000.0

    def run(self, plan: Plan, queries: Mapping[str, str]) -> RunRecord:
        problems = plan.validate()
        if problems:
            raise PlanError(problems)
        t0 = time.perf_counter()
        records: dict[str, StepRecord] = {}
        for layer in plan.layers():
            retrieves = [s for s in layer if s.op is Op.RETRIEVE]
            combines = [s for s in layer if s.op is not Op.RETRIEVE]
            if retrieves:
                with ThreadPoolExecutor(max_workers=min(self._workers, len(retrieves))) as pool:
                    futures = [(s, pool.submit(self._retrieve, s, queries.get(s.id), records))
                               for s in retrieves]
                    for s, f in futures:
                        records[s.id] = f.result()
            for s in combines:
                records[s.id] = self._combine(s, records)
        answer = emit(plan, records)
        return RunRecord(records, answer, (time.perf_counter() - t0) * 1000.0)

    # ------------------------------------------------------------------ retrieve

    def _retrieve(self, step: Step, query: str | None, records: Mapping[str, StepRecord]) -> StepRecord:
        t0 = time.perf_counter()
        rec = self._retrieve_inner(step, query, records)
        rec = self._containment(step, rec, records)
        rec.bind_origin = step.bind.origin if step.bind is not None else None
        rec.wall_ms = (time.perf_counter() - t0) * 1000.0
        if step.must_exist and rec.guarantee is Guarantee.EXACT and not rec.value:
            rec.premise_failed = True
        return rec

    def _containment(self, step: Step, rec: StepRecord, records) -> StepRecord:
        """A bind is an identifier restriction (Interface Specification section 3): when the step returns the same
        entity it was bound on, its result must lie inside the bound set. Compared as strings so that 12 and "12"
        are the same identifier. The counter ``outside_bound`` is kept for every same-entity bound set step; the
        step fails only inside the C5 scope (``plan.containment_applies``, Batch 99): a planner-written bind on
        the graph store may be a correct traversal (S1: duplicates of the bound questions)."""
        if (step.bind is None or step.output != step.bind.entity or step.kind is not Kind.SET
                or not isinstance(rec.value, frozenset)):
            return rec
        src = records.get(step.bind.input)
        if src is None or src.value is None:
            return rec
        allowed = {str(x) for x in src.value}
        outside = sum(1 for v in rec.value if str(v) not in allowed)
        rec.outside_bound = outside
        if outside and self._contain and containment_applies(step):
            return StepRecord(step.id, Status.FAILED, Guarantee.NONE, rows_read=rec.rows_read, calls=rec.calls,
                              batches=rec.batches, failed_batches=rec.failed_batches, bytes=rec.bytes,
                              bytes_out=rec.bytes_out, cap_hit=rec.cap_hit, nulls_dropped=rec.nulls_dropped,
                              error=f"containment violated: {outside} of {len(rec.value)} returned identifiers "
                                    f"are not in the bound set of {len(allowed)}", outside_bound=outside)
        return rec

    def _retrieve_inner(self, step: Step, query: str | None, records) -> StepRecord:
        def failed(msg: str) -> StepRecord:
            return StepRecord(step.id, Status.FAILED, Guarantee.NONE, error=msg)

        if not query or not query.strip():
            return failed("no native query for this step")
        client = self._clients.get(step.store)
        if client is None:
            return failed(f"no client for store {step.store.value}")

        if step.bind is None:
            res = self._call(client, step, query, {}, self.cap_for(step))
            return self._single(step, res)

        src = records[step.bind.input]
        if src.value is None or src.guarantee is Guarantee.NONE:
            return failed(f"bound input {src.step_id} has no usable result")
        keys = sorted(src.value)
        if step.kind is Kind.SCALAR:
            # An aggregate over a bound set cannot be split into batches or bounded in general.
            if src.guarantee is not Guarantee.EXACT:
                return failed("a scalar over an inexact bound set has no guarantee")
            if not keys:
                return failed("a scalar over an empty bound set is not defined for every aggregate")
            if len(keys) > self._batch:
                return failed("a scalar over a bound set larger than one batch is not supported")
            return self._single(step, self._call(client, step, query,
                                                 {step.bind.name: keys}, self.cap_for(step)), bytes_out=logical_bytes(keys))
        if not keys:        # nothing to restrict to: the result is empty, no call needed
            return StepRecord(step.id, Status.COMPLETE, src.guarantee, value=frozenset())
        return self._batched(step, query, keys, src.guarantee, client)

    def _call(self, client: StoreClient, step: Step, query: str, binds, limit: int) -> "_Call":
        last: str | None = None
        calls = 0
        for _ in range(1 + self._retries):
            calls += 1
            try:
                return _Call(client.fetch(step, query, binds, limit), calls, None)
            except Exception as ex:                       # connection-level failure
                last = f"{type(ex).__name__}: {ex}"
        return _Call(None, calls, last)

    def _single(self, step: Step, call: "_Call", bytes_out: int = 0) -> StepRecord:
        if call.result is None:
            return StepRecord(step.id, Status.FAILED, Guarantee.NONE, calls=call.calls, error=call.error,
                              bytes_out=bytes_out)
        res = call.result
        n = len(res.values)
        base = dict(rows_read=n, calls=call.calls, batches=1, bytes=logical_bytes(res.values), bytes_out=bytes_out,
                    cap_hit=(step.kind is not Kind.SCALAR and not res.exhausted and res.error is None))
        if step.kind is Kind.SCALAR:
            ok = res.exhausted and res.error is None and n == 1
            return StepRecord(step.id, Status.COMPLETE if ok else Status.FAILED,
                              Guarantee.EXACT if ok else Guarantee.NONE,
                              value=res.values[0] if ok else None, error=None if ok else
                              (res.error or "scalar step did not return exactly one value"), **base)
        complete = res.exhausted and res.error is None
        values, nulls = _drop_nulls(step.kind, res.values)
        status = Status.COMPLETE if complete else (Status.PARTIAL if values else Status.FAILED)
        value = _as_value(step.kind, values)
        return StepRecord(step.id, status, G.seed(step.kind, status),
                          value=value if status is not Status.FAILED else None,
                          error=res.error, failed_batches=0 if complete else 1, nulls_dropped=nulls, **base)

    def _batched(self, step: Step, query: str, keys: list, src_g: Guarantee,
                 client: StoreClient) -> StepRecord:
        name = step.bind.name
        acc: set = set()
        calls = batches = failed = nbytes = nbytes_out = nulls = 0
        capped = False
        errors: list[str] = []
        for i in range(0, len(keys), self._batch):
            batch = keys[i:i + self._batch]
            room = self.cap_for(step) - len(acc)
            if room <= 0:
                capped = True
                break
            nbytes_out += logical_bytes(batch)
            call = self._call(client, step, query, {name: batch}, room)
            calls += call.calls
            batches += 1
            if call.result is None:
                failed += 1
                errors.append(call.error or "error")
                continue
            res = call.result
            nbytes += logical_bytes(res.values)
            kept, dropped = _drop_nulls(step.kind, res.values)
            nulls += dropped
            acc.update(kept)
            if res.error is not None:
                failed += 1
                errors.append(res.error)
            elif not res.exhausted:
                capped = True
                break
        total_batches = -(-len(keys) // self._batch)
        complete = (not capped) and failed == 0 and batches == total_batches
        base = dict(rows_read=len(acc), calls=calls, batches=batches, failed_batches=failed,
                    bytes=nbytes, bytes_out=nbytes_out, cap_hit=capped,
                    error="; ".join(errors) or ("result cap reached" if capped else None))
        if complete:
            status = Status.COMPLETE
        elif acc:
            status = Status.PARTIAL
        else:
            status = Status.FAILED
        own = G.seed(step.kind, status)
        g = G.retrieve_with_bind(src_g, own) if status is not Status.FAILED else Guarantee.NONE
        value = frozenset(acc) if status is not Status.FAILED else None
        return StepRecord(step.id, status, g, value=value, nulls_dropped=nulls, **base)

    # ------------------------------------------------------------------ combine

    def _combine(self, step: Step, records: Mapping[str, StepRecord]) -> StepRecord:
        ins = [records[i] for i in step.inputs]
        gs = [r.guarantee for r in ins]
        if any(r.value is None for r in ins) or Guarantee.NONE in gs:
            return StepRecord(step.id, Status.FAILED, Guarantee.NONE,
                              error="an input has no usable result")
        sets = [r.value for r in ins]
        if step.op is Op.INTERSECT:
            value, g = frozenset.intersection(*map(frozenset, sets)), G.intersect(gs)
        elif step.op is Op.UNION:
            value, g = frozenset().union(*sets), G.union(gs)
        elif step.op is Op.SUBTRACT:
            value, g = frozenset(sets[0]) - frozenset(sets[1]), G.subtract(gs[0], gs[1])
        elif step.op is Op.COUNT:
            value, g = len(sets[0]), G.count(gs[0])
        else:                                                    # pragma: no cover
            raise PlanError([f"unsupported operator {step.op}"])
        if g is Guarantee.NONE:
            return StepRecord(step.id, Status.FAILED, g, error="operands do not combine to a guarantee")
        status = Status.COMPLETE if g is Guarantee.EXACT else Status.PARTIAL
        return StepRecord(step.id, status, g, value=value)


@dataclass
class _Call:
    result: FetchResult | None
    calls: int
    error: str | None


def _drop_nulls(kind: Kind, values: Sequence) -> tuple[list, int]:
    """(values kept, number of nulls dropped). A null is never a valid identifier: a correct query returns one for an
    OPTIONAL MATCH or an outer join with no match, and kept in a set it would make a correct answer wrong, make the
    containment counter (C5) count it as outside the bound set, and break the sorting of a set that also holds an
    identifier. Only set steps are filtered (decision of 2026-11-28); a ranked or scalar step is unchanged."""
    if kind is not Kind.SET:
        return list(values), 0
    kept = [v for v in values if v is not None]
    return kept, len(values) - len(kept)


def _as_value(kind: Kind, values: Sequence):
    if kind is Kind.RANKED:
        return tuple(values)
    return frozenset(values)

