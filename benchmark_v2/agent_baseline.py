"""
benchmark_v2/agent_baseline.py
==============================
The free-form tool-use agent: the baseline that decides whether a federated query processor is
needed at all (checkpoint CP1).

One model (the same default as the planner and translator, decision D23) is given the same
service descriptions, schemas and identifier contract as our system, read-only access to the same
three stores through native query tools, a turn budget, and a typed final answer. It plans in
its own head, writes its own queries, reads results through its context and corrects itself
from the store's error messages. There is no plan language, no executor, no bind and no
guarantee level.

Two arms, so that the comparison is not made against a weak opponent:

* ``plain``   tools ``sql``, ``cypher``, ``es`` and ``final_answer``. Results come back as text
              (the first rows and a row count); identifiers can only move between stores by being
              read in the context and written into the next query.
* ``python``  plain plus a ``python`` tool whose helpers ``sql()``, ``cypher()`` and ``es()``
              return full result lists (up to the same cap H) into a Python process, so the agent
              can intersect and count in code. This is the strongest generic baseline: it is the
              executor written by the model.

What is held equal to the federation system: model, schemas and identifier contract, the hard cap
H on the rows of one native call, read-only stores, and the statement and transaction timeouts.
What differs, deliberately and as a disclosed asymmetry: our translator sees the store's EXPLAIN
check before a query runs and the executor's rules (no LIMIT, one statement); the agent sees the
store's error after the query ran and may retry within its turn budget.

    python -m benchmark_v2.agent_baseline --questions data/questions_v2_dev_classD_probe.jsonl \
        --templates D01,D04,D05,D07 --limit 6 --arm plain --out data/agent_plain.json
"""

from __future__ import annotations

import argparse
import builtins
import contextlib
import io
import json
import math
import os
import re
import signal
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from benchmark_v2 import resume

CAP = 10_000                 # hard cap H on the rows of one native call (same as the federation run)
SHOW_ROWS = 50               # rows of a result shown to the model; the answer cap, so a complete answer is always visible
SHOW_CHARS = 5000            # characters of a tool result shown to the model
PYTHON_SECONDS = 30
DEFAULT_MAX_TURNS = 10
DEFAULT_MAX_TOKENS = 4096     # a reply is not cut off in the middle of a tool call or of python code

ARMS = ("plain", "python")
# The Python arm's system prompt and tool definitions at the defaults, as SHA-256 of the prompt text and of the tool
# list in sorted-key JSON. Equal to those of commit 6371669, from which the cp1b Python agent runs were made (checked
# 2026-11-29); the registered agent arm runs under them (decision 10 of 2026-11-15) and a test pins them (Batch 114).
CP1B_PYTHON_ARM = {"system_prompt_sha256": "db601ea7bb755c2a7e9cffc679e886c3b4f5b5bf96fbac7479caa51bb7182a92",
                   "tools_sha256": "137cb6cd060c30804d7048260c763a696bf08489115e4e1e0f17b8cc74e45473"}


# ----------------------------------------------------------------------------- stores

@dataclass
class RawResult:
    columns: list[str]
    rows: list[list]
    exhausted: bool = True         # False when more rows existed than were returned


class Stores(Protocol):
    def sql(self, query: str, limit: int) -> RawResult: ...
    def cypher(self, query: str, limit: int) -> RawResult: ...
    def es(self, body: dict, limit: int) -> RawResult: ...


def _plain(v: Any) -> Any:
    from decimal import Decimal
    if isinstance(v, Decimal):
        return int(v) if v == v.to_integral_value() else float(v)
    return v


class LiveStores:
    """Read-only access to the local docker stores, configured like ``live_clients``."""

    def __init__(self, env: Mapping[str, str] | None = None, *, pg_timeout_ms: int = 20_000,
                 neo_timeout_s: float = 20.0):
        e = env if env is not None else os.environ
        self._pg_dsn = e.get("PG_DSN", "postgresql://heterorag:heterorag_secret@localhost:5432/heterorag")
        self._pg_timeout, self._neo_timeout = pg_timeout_ms, neo_timeout_s
        from neo4j import READ_ACCESS, GraphDatabase
        self._driver = GraphDatabase.driver(e.get("NEO4J_URI", "bolt://localhost:7687"),
                                            auth=(e.get("NEO4J_USER", "neo4j"),
                                                  e.get("NEO4J_PASSWORD", "heterorag_secret")))
        self._read = READ_ACCESS
        from elasticsearch import Elasticsearch
        from heterorag.es_index import INDEX_NAME
        self._es = Elasticsearch(e.get("ES_URL", "http://localhost:9200"), request_timeout=60)
        self._index = INDEX_NAME

    def sql(self, query: str, limit: int) -> RawResult:
        import psycopg2
        conn = psycopg2.connect(self._pg_dsn)
        try:
            conn.set_session(readonly=True)
            with conn.cursor() as c0:
                c0.execute("SET LOCAL statement_timeout = %s", (self._pg_timeout,))
            with conn.cursor(name="agent_read") as cur:
                cur.execute(query)
                rows = cur.fetchmany(limit + 1)
                cols = [d[0] for d in (cur.description or [])]
            return RawResult(cols, [[_plain(v) for v in r] for r in rows[:limit]], len(rows) <= limit)
        finally:
            try:
                conn.rollback()
            finally:
                conn.close()

    def cypher(self, query: str, limit: int) -> RawResult:
        from neo4j import unit_of_work

        @unit_of_work(timeout=self._neo_timeout)
        def work(tx):
            res = tx.run(query)
            keys = list(res.keys())
            rows = []
            for rec in res:
                rows.append([_plain(v) for v in rec.values()])
                if len(rows) > limit:
                    break
            return keys, rows

        with self._driver.session(default_access_mode=self._read) as s:
            keys, rows = s.execute_read(work)
        return RawResult(keys, rows[:limit], len(rows) <= limit)

    def es(self, body: dict, limit: int) -> RawResult:
        body = dict(body)
        size = int(body.get("size", 10))
        if size > limit:
            raise ValueError(f"size {size} is above the cap {limit}")
        body.pop("pit", None)
        body.setdefault("track_total_hits", True)
        resp = self._es.search(index=self._index, body=body)
        hits = resp["hits"]["hits"]
        cols = sorted({k for h in hits for k in (h.get("_source") or {})})
        rows = [[(h.get("_source") or {}).get(c) for c in cols] for h in hits]
        total = resp["hits"].get("total", {})
        more = isinstance(total, dict) and total.get("value", 0) > len(hits)
        return RawResult(cols, rows, not more)


# ----------------------------------------------------------------------------- tools

def _qschema(desc: str) -> dict:
    return {"type": "object", "properties": {"query": {"type": "string", "description": desc}},
            "required": ["query"]}


def tool_definitions(arm: str, cap: int) -> list[dict]:
    tools = [
        {"name": "sql", "description": "Run one read-only PostgreSQL SELECT on the user-activity service. "
         f"Returns the columns, the first rows and the number of rows returned (at most {cap}).",
         "input_schema": _qschema("one SELECT statement")},
        {"name": "cypher", "description": "Run one read-only Cypher query on the knowledge-graph service. "
         f"Returns the columns, the first rows and the number of rows returned (at most {cap}).",
         "input_schema": _qschema("one Cypher query ending in RETURN")},
        {"name": "es", "description": "Run one Elasticsearch search body on the content service. Use "
         '"_source" to choose fields and "size" (at most ' + str(cap) + ") to get more than 10 hits.",
         "input_schema": {"type": "object", "properties": {"body": {"type": "object"}}, "required": ["body"]}},
    ]
    if arm == "python":
        tools.append({"name": "python", "description":
                      "Run Python code. Helpers sql(query), cypher(query) and es(body) return the full result "
                      f"as a list of rows, each row a tuple of the columns (at most {cap} rows; the list has "
                      ".truncated, True if more rows existed, and .columns). "
                      "Use print() to see output. Modules: collections, itertools, math, json, re, statistics. "
                      "Variables persist between calls for this question.",
                      "input_schema": {"type": "object", "properties": {"code": {"type": "string"}},
                                       "required": ["code"]}})
    tools.append({"name": "final_answer", "description":
                  "Give the final answer. kind 'set': values are distinct identifiers; 'ranked': values in order; "
                  "'number': put the number in 'number'; 'abstain': the question cannot be answered, give a reason.",
                  "input_schema": {"type": "object", "properties": {
                      "kind": {"type": "string", "enum": ["set", "ranked", "number", "abstain"]},
                      "values": {"type": "array", "items": {}},
                      "number": {"type": "number"},
                      "reason": {"type": "string"}}, "required": ["kind"]}})
    return tools


def build_system_prompt(desc: Mapping, arm: str, cap: int, max_turns: int, *, show_rows: int = SHOW_ROWS) -> str:
    from heterorag.federation.contract import ID_CONTRACT
    from heterorag.federation.plan import Store
    from heterorag.federation.translator import _doc_schema, _graph_schema, _sql_schema
    blocks = []
    for store, key, schema in ((Store.SQL, "sql", _sql_schema), (Store.GRAPH, "cypher", _graph_schema),
                               (Store.DOC, "es", _doc_schema)):
        d = desc[store]
        ident = "; ".join(f"{e}: {s}" for e, s in ID_CONTRACT[store].items())
        blocks.append(f"SERVICE {d.display_name} (tool: {key})\n{d.capability_summary or ''}\n"
                      f"Identifiers: {ident}\n\n{schema(d)}")
    py = ("\nThe python tool lets you keep whole result sets in variables and combine them in code; "
          "prefer it when a result is larger than the rows shown to you.\n" if arm == "python" else "")
    return f"""You answer questions about Stack Overflow data that is spread over three autonomous services, each with its own database. You have read-only query tools for each. No single query can join across services: combine results yourself.

{chr(10).join(blocks)}

NOTES
- Tag names are strings, other identifiers are integers. DUPLICATE_OF points from the duplicate to the question it duplicates. Match CO_OCCURS_WITH without direction.
- In PostgreSQL quote the column names class, date and count with double quotes. For a year use EXTRACT(YEAR FROM creation_date).
- Text values (names, tags, locations) are compared without regard to case: lower() in SQL, toLower() in Cypher, and "case_insensitive": true on a term over a keyword field in Elasticsearch.
- For a condition on words in text use an Elasticsearch match query with "operator": "and" and a term on doc_type, so that whole words match.
- A single call returns at most {cap} rows. You see only the first {show_rows} rows of a result and the number of rows returned.{py}
ANSWERING
- Finish by calling final_answer exactly once, with every identifier asked for (a set), the ordered identifiers (ranked) or the number. If a count is asked, answer with kind 'number'.
- You have at most {max_turns} turns, each turn may use several tools. Call final_answer before the budget is spent. If the question cannot be answered from these services, call final_answer with kind 'abstain'."""


# ----------------------------------------------------------------------------- python tool

class Rows(list):
    """A result list that remembers whether the cap truncated it."""
    truncated: bool = False
    columns: list = []


_ALLOWED_MODULES = {"collections", "itertools", "math", "json", "re", "statistics", "functools"}
_SAFE_BUILTINS = {n: getattr(builtins, n) for n in (
    "abs all any bool dict enumerate filter float frozenset int isinstance len list map max min "
    "next range reversed round set sorted str sum tuple zip print repr sorted divmod pow "
    "ValueError KeyError TypeError IndexError Exception StopIteration type hasattr getattr chr ord iter bytes "
    "format callable issubclass RuntimeError AttributeError NotImplementedError AssertionError ZeroDivisionError "
    "LookupError".split())}


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in _ALLOWED_MODULES:
        raise ImportError(f"import of {name!r} is not allowed")
    return __import__(name, globals, locals, fromlist, level)


class _Timeout(Exception):
    pass


@contextlib.contextmanager
def _alarm(seconds: int):
    """Interrupt runaway code with SIGALRM (main thread on Unix); elsewhere there is no timeout."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def handler(signum, frame):
        raise _Timeout(f"the code ran longer than {seconds} s")

    try:
        old = signal.signal(signal.SIGALRM, handler)
    except ValueError:                                   # not the main thread
        yield
        return
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def run_python(code: str, stores: Stores, cap: int, seconds: int = PYTHON_SECONDS,
               on_rows: Callable[[int], None] | None = None, ns: dict | None = None,
               max_chars: int = SHOW_CHARS) -> tuple[str, bool]:
    """Execute model-written code against read-only helpers. Returns (output text, error?).
    ``ns`` is the namespace of the question: variables set by one call are there in the next, as in
    a notebook. The restricted builtins guard against accidents; this is not a security boundary
    (do not run it on data an attacker can write to)."""
    def wrap(fn):
        def helper(arg):
            r = fn(arg, cap)
            if on_rows:
                on_rows(len(r.rows))
            rows = Rows(tuple(x) for x in r.rows)             # always tuples, as the tool description says
            rows.truncated, rows.columns = not r.exhausted, list(r.columns)
            return rows
        return helper

    ns = {} if ns is None else ns
    ns.update({"__builtins__": {**_SAFE_BUILTINS, "__import__": _restricted_import},
               "sql": wrap(stores.sql), "cypher": wrap(stores.cypher), "es": wrap(stores.es)})
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), _alarm(seconds):
            exec(compile(code, "<agent>", "exec"), ns)
        err = False
        text = out.getvalue()
    except BaseException as ex:                         # model code may raise anything
        if isinstance(ex, (KeyboardInterrupt, SystemExit)) and not isinstance(ex, _Timeout):
            raise
        err = True
        text = out.getvalue() + f"\n{type(ex).__name__}: {ex}"
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... (output truncated at {max_chars} characters)"
    return text.strip() or "(no output)", err


def render_rows(res: RawResult, show: int = SHOW_ROWS, max_chars: int = SHOW_CHARS) -> str:
    payload: dict[str, Any] = {"columns": res.columns, "rows": res.rows[:show],
                               "rows_returned": len(res.rows), "all_rows_returned": res.exhausted}
    if len(res.rows) > show:
        payload["note"] = f"only the first {show} rows are shown"
    text = json.dumps(payload, default=str)
    return text if len(text) <= max_chars else text[:max_chars] + " ... (truncated)"


# ----------------------------------------------------------------------------- the model

@dataclass
class Call:
    id: str
    name: str
    input: dict


@dataclass
class Turn:
    content: list[dict]            # assistant content blocks, in API format
    calls: list[Call]
    text: str = ""
    prompt_tokens: int = 0
    reply_tokens: int = 0
    seconds: float = 0.0
    model: str = ""
    stop_reason: str = ""


class AgentLLM(Protocol):
    def turn(self, system: str, messages: list[dict], tools: list[dict], max_tokens: int) -> Turn: ...


class AnthropicAgent:
    """Native tool use through the Anthropic Messages API. Retries transient errors like the
    federation's provider; sampling is the model default."""

    def __init__(self, model: str | None = None, client=None, retries: int = 4):
        from heterorag.federation.llm_config import DEFAULT_MODEL
        self.model = model or os.environ.get("HETERORAG_AGENT_MODEL") or DEFAULT_MODEL
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"),
                                         timeout=float(os.environ.get("HETERORAG_API_TIMEOUT", "180")))
        self._client, self._retries = client, retries
        self.models_seen: set[str] = set()
        self.sampling_modes: set[str] = set()

    def sampling_sent(self) -> str:
        return _sampling_sent(self)

    def turn(self, system: str, messages: list[dict], tools: list[dict], max_tokens: int) -> Turn:
        from heterorag.llm_provider import is_retryable_error
        t0, last = time.perf_counter(), None
        for attempt in range(self._retries + 1):
            try:
                r = self._client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                                 messages=messages, tools=tools)
                self.sampling_modes.add("model_default")             # no temperature or other sampling field is sent
                break
            except Exception as ex:
                last = ex
                if attempt == self._retries or not is_retryable_error(ex):
                    raise
                time.sleep(min(2 ** attempt, 20))
        else:                                                         # pragma: no cover
            raise last
        content, calls, text = [], [], []
        for b in r.content:
            if b.type == "text":
                content.append({"type": "text", "text": b.text})
                text.append(b.text)
            elif b.type == "tool_use":
                content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
                calls.append(Call(b.id, b.name, dict(b.input)))
        if getattr(r, "model", None):
            self.models_seen.add(r.model)
        return Turn(content, calls, "".join(text), r.usage.input_tokens, r.usage.output_tokens,
                    time.perf_counter() - t0, getattr(r, "model", "") or "", r.stop_reason or "")


def _sampling_sent(llm: Any) -> str:
    """What the calls made so far carried, in the words of the pipeline's provider (``sampling_sent`` there):
    ``model_default`` when no temperature was sent, ``none`` before any call."""
    modes = getattr(llm, "sampling_modes", None) or set()
    return "+".join(sorted(modes)) if modes else "none"


def _get(o: Any, key: str, default: Any = None) -> Any:
    """A field of a response that may be a dict or an object (the Ollama client returns either)."""
    if isinstance(o, dict):
        return o.get(key, default)
    return getattr(o, key, default)


class OllamaAgent:
    """Tool use through a local Ollama model (``HETERORAG_AGENT_MODEL=ollama:<name>``).

    The loop speaks the Anthropic block format; this adapter converts it to Ollama chat messages and back
    and changes nothing else: the same system prompt, tools, turn budget and display limits. Sampling is the
    model default, the context window is fixed (HETERORAG_OLLAMA_NUM_CTX) and a conversation that would fill
    it is refused, because Ollama would drop the start of the prompt without saying so.

    Protocol conversion that is counted, not hidden (``stats``): arguments that arrive as a JSON string
    instead of an object, and ``values`` of a final answer that arrive as a JSON string. Token counts of later
    turns can be lower than the real prompt size because Ollama reuses its prompt cache, so cost is not
    compared across backends; accuracy is.
    """

    def __init__(self, model: str | None = None, client=None, retries: int = 4, num_ctx: int | None = None,
                 host: str | None = None, timeout: float | None = None):
        from heterorag.federation.llm_config import OLLAMA_PREFIX, ollama_settings, split_model
        raw = model or os.environ.get("HETERORAG_AGENT_MODEL") or ""
        self.model = split_model(raw)[1] if raw.startswith(OLLAMA_PREFIX) else raw
        cfg = ollama_settings()
        self.num_ctx = num_ctx or cfg["num_ctx"]
        self.think = cfg["think"]                                  # None: the model's own reasoning mode
        if client is None:
            import ollama
            client = ollama.Client(host=host or cfg["host"], timeout=timeout or cfg["timeout"])
        self._client, self._retries = client, retries
        self.models_seen: set[str] = set()
        self.stats = {"arguments_as_text": 0, "values_as_text": 0, "unreadable_arguments": 0}
        self._ids = 0
        self.sampling_modes: set[str] = set()

    def sampling_sent(self) -> str:
        return _sampling_sent(self)

    # -- conversion

    @staticmethod
    def to_messages(system: str, messages: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        names: dict[str, str] = {}
        for m in messages:
            c = m["content"]
            if isinstance(c, str):
                out.append({"role": m["role"], "content": c})
            elif m["role"] == "user":
                for b in c:
                    if b["type"] == "tool_result":
                        out.append({"role": "tool", "tool_name": names.get(b["tool_use_id"], ""), "content": str(b["content"])})
                    elif b["type"] == "text":
                        out.append({"role": "user", "content": b["text"]})
            else:
                calls = []
                for b in c:
                    if b["type"] == "tool_use":
                        names[b["id"]] = b["name"]
                        calls.append({"function": {"name": b["name"], "arguments": b["input"]}})
                msg = {"role": "assistant", "content": "".join(b["text"] for b in c if b["type"] == "text")}
                thought = "".join(b["thinking"] for b in c if b["type"] == "thinking")
                if thought:                         # a reasoning model keeps its own reasoning between tool calls
                    msg["thinking"] = thought
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
        return out

    @staticmethod
    def to_tools(tools: list[dict]) -> list[dict]:
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                  "parameters": t["input_schema"]}} for t in tools]

    def _arguments(self, raw: Any) -> dict:
        if isinstance(raw, str):
            self.stats["arguments_as_text"] += 1
            try:
                raw = json.loads(raw)
            except ValueError:
                self.stats["unreadable_arguments"] += 1
                return {}
        if not isinstance(raw, dict):
            self.stats["unreadable_arguments"] += 1
            return {}
        raw = dict(raw)
        if isinstance(raw.get("values"), str):
            try:
                raw["values"] = json.loads(raw["values"])
                self.stats["values_as_text"] += 1
            except ValueError:
                pass
        return raw

    # -- one turn

    def turn(self, system: str, messages: list[dict], tools: list[dict], max_tokens: int) -> Turn:
        from heterorag.llm_provider import is_retryable_error, OllamaProvider
        msgs = self.to_messages(system, messages)
        chars = sum(len(str(m.get("content", ""))) + len(str(m.get("thinking", ""))) +
                    len(json.dumps(m.get("tool_calls", []), default=str)) for m in msgs)
        if chars / OllamaProvider.CHARS_PER_TOKEN > 0.9 * self.num_ctx:
            raise RuntimeError(f"the conversation (about {int(chars / OllamaProvider.CHARS_PER_TOKEN)} tokens) would fill more than "
                               f"90 percent of the context window ({self.num_ctx}); Ollama would drop its start. "
                               f"Raise HETERORAG_OLLAMA_NUM_CTX")
        t0, last = time.perf_counter(), None
        for attempt in range(self._retries + 1):
            try:
                extra = {} if self.think is None else {"think": self.think}
                r = self._client.chat(model=self.model, messages=msgs, tools=self.to_tools(tools),
                                      options={"num_predict": max_tokens, "num_ctx": self.num_ctx}, **extra)
                self.sampling_modes.add("model_default")             # the options carry no temperature
                break
            except Exception as ex:
                last = ex
                if attempt == self._retries or not is_retryable_error(ex):
                    raise
                code = getattr(ex, "status_code", None) or getattr(getattr(ex, "response", None), "status_code", None)
                self.stats["retries"] = self.stats.get("retries", 0) + 1
                self.stats[f"retry_status_{code}"] = self.stats.get(f"retry_status_{code}", 0) + 1
                time.sleep(min(2 ** attempt, 20))
        else:                                                         # pragma: no cover
            raise last
        msg = _get(r, "message", {})
        text = OllamaProvider.without_think(_get(msg, "content", "") or "")
        thought = _get(msg, "thinking", "") or ""
        content: list[dict] = [{"type": "thinking", "thinking": thought}] if thought else []
        if thought:
            self.stats["thinking_turns"] = self.stats.get("thinking_turns", 0) + 1
        if text:
            content.append({"type": "text", "text": text})
        calls: list[Call] = []
        for tc in _get(msg, "tool_calls", None) or []:
            fn = _get(tc, "function", {})
            self._ids += 1
            cid = f"call_{self._ids}"
            args = self._arguments(_get(fn, "arguments", {}))
            content.append({"type": "tool_use", "id": cid, "name": _get(fn, "name", ""), "input": args})
            calls.append(Call(cid, str(_get(fn, "name", "")), args))
        self.models_seen.add(str(_get(r, "model", "") or self.model))     # what the server says it ran
        stop = "max_tokens" if _get(r, "done_reason", "") == "length" else ("tool_use" if calls else "end_turn")
        return Turn(content, calls, text, int(_get(r, "prompt_eval_count", 0) or 0), int(_get(r, "eval_count", 0) or 0),
                    time.perf_counter() - t0, self.model, stop)


def make_agent(model: str | None = None):
    """The agent's model client: a local Ollama model for ``ollama:<name>``, the Anthropic API otherwise."""
    name = model or os.environ.get("HETERORAG_AGENT_MODEL") or ""
    return OllamaAgent(name) if name.startswith("ollama:") else AnthropicAgent(name or None)


# ----------------------------------------------------------------------------- the loop

_FINAL_KEYS = {"kind", "values", "number", "reason"}
_FINAL_KINDS = {"set", "ranked", "number", "abstain"}


def parse_text_answer(text: str) -> dict | None:
    """The final_answer payload a reply wrote out as text instead of calling the tool, or None.

    Deliberately narrow. The whole reply (one optional json code fence aside) must be a single JSON object
    whose keys are among those of the final_answer tool, with a valid kind, a list for 'values' when the kind
    is set or ranked and a number for 'number' when the kind is number. Prose around it, a second object,
    an unknown key or a wrong type all give None, and the reply then counts as having no tool call.

    One wrapper is read: the tool call written as text, ``{"name": "final_answer", "arguments": {...}}`` with exactly
    those two keys, whose arguments are then checked as above. It names the tool and carries its schema, so it
    is the same answer in another envelope. A call to any other tool written as text is not executed, and a
    wrapper of another shape (markup around the object, a different name) is not read."""
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t[: t.rfind("```")] if "```" in t else t
        t = t.strip()
    if not (t.startswith("{") and t.endswith("}")):
        return None
    try:
        p = json.loads(t)
    except ValueError:
        return None
    if isinstance(p, dict) and set(p) == {"name", "arguments"} and p["name"] == "final_answer" and isinstance(p["arguments"], dict):
        p = p["arguments"]              # a tool call written out as text: its name is the tool's, its arguments the schema
    if not isinstance(p, dict) or not set(p) <= _FINAL_KEYS or p.get("kind") not in _FINAL_KINDS:
        return None
    if p["kind"] in ("set", "ranked") and not isinstance(p.get("values"), list):
        return None
    if p["kind"] == "number":
        n = p.get("number")
        if isinstance(n, bool) or not isinstance(n, (int, float)):
            return None
    return p


@dataclass
class AgentResult:
    kind: str | None = None            # set | ranked | number | abstain, as the agent gave it
    values: list = field(default_factory=list)
    number: float | None = None
    reason: str = ""
    stop: str = ""                     # answered | max_turns | no_tool | error
    source: str = "tool"               # tool: a final_answer call | text: the reply text, read as one (accept_text_final)
    infra: bool = False                # stop == "error" because the model API could not be reached
    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    prompt_tokens: int = 0
    reply_tokens: int = 0
    llm_seconds: float = 0.0
    rows_read: int = 0
    store_ms: float = 0.0
    transcript: list[dict] = field(default_factory=list)

    @property
    def answered(self) -> bool:
        return self.stop == "answered" and self.kind is not None


def _brief(x: Any, n: int) -> str:
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    return s if len(s) <= n else s[:n] + "..."


def _ends(text: str, head: int = 300, tail: int = 300) -> str:
    """The start and the end of a reply without a tool call. The end is kept because it is where a final answer
    written as text sits; a reply of at most head + tail characters is kept whole."""
    s = text if isinstance(text, str) else json.dumps(text, default=str)
    if len(s) <= head + tail:
        return s
    return f"{s[:head]} ... [{len(s) - head - tail} characters omitted] ... {s[-tail:]}"


def run_agent(question: str, llm: AgentLLM, stores: Stores, system: str, tools: list[dict], *,
              arm: str, cap: int = CAP, max_turns: int = DEFAULT_MAX_TURNS,
              max_tokens: int = DEFAULT_MAX_TOKENS, show_rows: int = SHOW_ROWS,
              show_chars: int = SHOW_CHARS, accept_text_final: bool = False) -> AgentResult:
    res = AgentResult()
    messages: list[dict] = [{"role": "user", "content": question}]
    nudged = False
    py_ns: dict = {}                                       # the python tool's variables for this question

    def count_rows(n: int):
        res.rows_read += n

    for _ in range(max_turns):
        try:
            t = llm.turn(system, messages, tools, max_tokens)
        except Exception as ex:
            res.stop, res.reason = "error", f"{type(ex).__name__}: {str(ex)[:200]}"
            res.infra = resume.is_infra_exception(ex)
            return res
        res.turns += 1
        res.prompt_tokens += t.prompt_tokens
        res.reply_tokens += t.reply_tokens
        res.llm_seconds += t.seconds
        if t.stop_reason not in ("tool_use", "end_turn", ""):
            # e.g. "max_tokens": the reply was cut off, possibly in the middle of a tool call
            res.transcript.append({"tool": "_turn", "stop_reason": t.stop_reason,
                                   "calls": len(t.calls), "text": _brief(t.text, 200)})
        messages.append({"role": "assistant", "content": t.content})
        if not t.calls:
            res.transcript.append({"tool": "_text", "text": _ends(t.text), "reply_tokens": t.reply_tokens})   # what a reply without a tool call said (its start and its end) and how many tokens the server says it generated
            p = parse_text_answer(t.text) if accept_text_final else None
            if p is not None:
                res.stop, res.source = "answered", "text"
                res.kind = str(p["kind"])
                res.values = list(p.get("values") or [])
                res.number = p.get("number")
                res.reason = str(p.get("reason") or "")
                return res
            if nudged:
                res.stop = "no_tool"
                return res
            nudged = True
            messages.append({"role": "user", "content": "Use the tools, and finish with final_answer."})
            continue
        results = []
        for c in t.calls:
            if c.name == "final_answer":
                res.stop = "answered"
                res.kind = str(c.input.get("kind", ""))
                res.values = list(c.input.get("values") or [])
                res.number = c.input.get("number")
                res.reason = str(c.input.get("reason") or "")
                res.transcript.append({"tool": "final_answer", "input": _brief(c.input, 300)})
                return res
            res.tool_calls += 1
            t0 = time.perf_counter()
            err = False
            seen: dict[str, Any] = {}          # what the store returned against what the model was shown
            try:
                if c.name in ("sql", "cypher", "es"):
                    if c.name == "es":
                        r = stores.es(dict(c.input["body"]), cap)
                    else:
                        r = (stores.sql if c.name == "sql" else stores.cypher)(str(c.input["query"]), cap)
                    res.rows_read += len(r.rows)
                    out = render_rows(r, show_rows, show_chars)
                    seen = {"rows": len(r.rows), "exhausted": bool(r.exhausted), "shown": min(show_rows, len(r.rows))}
                elif c.name == "python" and arm == "python":
                    out, err = run_python(str(c.input["code"]), stores, cap,
                                          on_rows=count_rows, ns=py_ns, max_chars=show_chars)
                else:
                    out, err = f"unknown tool {c.name!r}", True
            except Exception as ex:
                out, err = f"{type(ex).__name__}: {' '.join(str(ex).split())[:400]}", True
            res.store_ms += (time.perf_counter() - t0) * 1000.0
            res.tool_errors += err
            cut = "truncated" in out[-80:]
            res.transcript.append({"tool": c.name, "input": _brief(c.input, 600),
                                   "input_full": dict(c.input),           # the whole query or code, for the case sheets (Batch 115)
                                   "result": _brief(out, 600 if err else 300), "error": err,
                                   "chars": len(out), "cut": cut, **seen})
            results.append({"type": "tool_result", "tool_use_id": c.id, "content": out, "is_error": err})
        messages.append({"role": "user", "content": results})
    res.stop = "max_turns"
    return res


# ----------------------------------------------------------------------------- scoring

def _norm(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def score(rec: dict, res: AgentResult) -> dict:
    """Outcome and set-level precision, recall and F1 against the gold answer."""
    at, gold = rec["answer_type"], rec["gold"]
    out = {"outcome": "no_answer", "precision": None, "recall": None, "f1": None}
    if not res.answered:
        return out
    if res.kind == "abstain":
        out["outcome"] = "abstain_unexpected"
        return out
    if at == "scalar":
        want = {"number"}
        got_ok = res.kind in want and res.number is not None
        if not got_ok:
            out["outcome"] = "wrong"
            return out
        ok = math.isclose(float(res.number), float(gold), rel_tol=0, abs_tol=1e-9)
        out.update(outcome="correct" if ok else "wrong")
        return out
    if res.kind not in ("set", "ranked"):
        out["outcome"] = "wrong"
        return out
    got = [_norm(v) for v in res.values]
    want = [_norm(v) for v in gold]
    gs, ws = set(got), set(want)
    if not gs and not ws:               # N1: same rule as ``run_slice.answer_scores``
        out.update(outcome="correct", precision=1.0, recall=1.0, f1=1.0)
        return out
    tp = len(gs & ws)
    p = tp / len(gs) if gs else 0.0
    r = tp / len(ws) if ws else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    exact = (got == want) if at == "ranked" else (gs == ws and len(got) == len(gs))
    out.update(outcome="correct" if exact else "wrong", precision=round(p, 4), recall=round(r, 4),
               f1=round(f1, 4))
    return out


# ----------------------------------------------------------------------------- the answer in the pipeline's terms (Batch 114)

_INT = re.compile(r"-?(0|[1-9][0-9]*)")


def canonical(v: Any) -> Any:
    """One answer item as the stores give it: an integral number or a string of digits becomes an int, any other
    value its stripped text. The stores return integer ids, so an agent that writes "123" or 123.0 names the same item."""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if v.is_integer() else v
    t = v.strip() if isinstance(v, str) else json.dumps(v, sort_keys=True, default=str)
    return int(t) if _INT.fullmatch(t) else t


def repeats(res: AgentResult) -> int:
    """How many items of a set or ranked answer repeat an earlier item (after ``canonical``)."""
    if not res.answered or res.kind not in ("set", "ranked"):
        return 0
    items = [canonical(v) for v in res.values]
    return len(items) - len({json.dumps(x) for x in items})


def as_answer(res: AgentResult, answer_type: str | None = None):
    """The agent's answer as a pipeline ``Answer`` labelled EXACT (an agent gives no partial label), so that
    ``run_slice.classify`` and ``run_slice.answer_digest`` apply to it unchanged.

    A set becomes the sorted set of its distinct items (set semantics: a repeated item names the same item once);
    a ranked list keeps its order and its repeats; a number is a scalar. No answer and an abstention become an
    abstention. When ``answer_type`` (the question's) is given, a set answer to a ranked question is read as a
    ranked list in the order given, as the agent's own scorer reads it; an answer of any other kind than the
    question's type, or a number that is missing, is returned as None (wrong under both scorers)."""
    from heterorag.federation.answer import Answer, Guarantee
    if not res.answered:
        return Answer("abstain", None, Guarantee.NONE, reason=f"no_answer: {res.stop}")
    if res.kind == "abstain":
        return Answer("abstain", None, Guarantee.NONE, reason=res.reason)
    items = [canonical(v) for v in res.values]
    if res.kind == "ranked" or (res.kind == "set" and answer_type == "ranked"):
        a = Answer("ranked", items, Guarantee.EXACT)
    elif res.kind == "set":
        uniq = {json.dumps(x): x for x in items}
        a = Answer("ids", sorted(uniq.values(), key=str), Guarantee.EXACT)
    elif res.kind == "number" and isinstance(res.number, (int, float)) and not isinstance(res.number, bool):
        a = Answer("scalar", canonical(res.number), Guarantee.EXACT)
    else:
        return None
    if answer_type is not None and a.type != {"ids": "ids", "ranked": "ranked", "scalar": "scalar"}.get(answer_type):
        return None
    return a


def answer_digest(res: AgentResult) -> dict:
    """``run_slice.answer_digest`` of the answer: type, size, SHA-1 of the items and the first 20 (a set on its
    distinct items), so that the ambiguity rule and the case sheets read agent rows as they read pipeline rows."""
    from benchmark_v2.run_slice import answer_digest as pipeline_digest
    a = as_answer(res)
    if a is None:
        return {"type": "invalid", "kind": res.kind}
    return pipeline_digest(a)


def classify_as_pipeline(rec: dict, res: AgentResult) -> str:
    """The outcome ``run_slice.classify`` gives the agent's answer (set semantics). It differs from ``score`` in
    two ways only, both stated in tests/benchmark_v2/test_agent_scorer_agreement.py: a set answer that repeats an
    item is correct here when its distinct items are the gold set (``score``: wrong), and a number must equal the
    gold exactly (``score`` accepts a difference up to 1e-9). No answer is an unexpected abstention here
    (``score``: no_answer); both are abstentions."""
    from benchmark_v2.run_slice import classify
    a = as_answer(res, rec["answer_type"])
    return "wrong" if a is None else classify(a, rec)


# ----------------------------------------------------------------------------- one question, report

def run_one(rec: dict, llm: AgentLLM, stores: Stores, system: str, tools: list[dict], *, arm: str,
            cap: int, max_turns: int, max_tokens: int = DEFAULT_MAX_TOKENS, show_rows: int = SHOW_ROWS,
            show_chars: int = SHOW_CHARS, accept_text_final: bool = False) -> dict:
    t0 = time.perf_counter()
    before = dict(llm.stats) if isinstance(getattr(llm, "stats", None), dict) else {}
    res = run_agent(rec["text"], llm, stores, system, tools, arm=arm, cap=cap, max_turns=max_turns,
                    max_tokens=max_tokens, show_rows=show_rows, show_chars=show_chars,
                    accept_text_final=accept_text_final)
    row = {"question_id": rec["question_id"], "template": rec["template"], "class": rec.get("class"),
           "split": rec["split"], "stratum": rec.get("stratum"), "text": rec["text"], "arm": arm,
           **score(rec, res),
           "outcome_classify": classify_as_pipeline(rec, res), "answer_digest": answer_digest(res),
           "answer_repeats": repeats(res),
           "answer_kind": res.kind, "answer_source": res.source if res.answered else None,
           "stop": res.stop, "reason": res.reason, "turns": res.turns,
           "tool_calls": res.tool_calls, "tool_errors": res.tool_errors,
           "usage": {"prompt_tokens": res.prompt_tokens, "reply_tokens": res.reply_tokens,
                     "calls": res.turns, "seconds": round(res.llm_seconds, 2)},
           "rows_read": res.rows_read, "store_ms": round(res.store_ms, 1),
           "total_s": round(time.perf_counter() - t0, 2)}
    if res.infra:
        row["infra"] = True                                   # not a result of the method: redone on resume
    after = getattr(llm, "stats", None)
    if isinstance(after, dict):                               # the adapter's counters for this question alone:
        delta = {k: v - before.get(k, 0) for k, v in after.items() if v - before.get(k, 0)}   # a resume restarts
        if delta:                                             # the process-wide ones, these add up over a run
            row["adapter"] = delta
    if rec["split"] == "dev":
        row["transcript"] = res.transcript
        if row["outcome"] == "wrong":
            row["got"] = res.number if rec["answer_type"] == "scalar" else res.values[:20]
    return row


def summarise(rows: list[dict]) -> str:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["template"]].append(r)
    lines = [f"{'template':8s} {'n':>3s} {'correct':>7s} {'wrong':>5s} {'abstain':>7s} {'no_ans':>6s} "
             f"{'mean_f1':>7s} {'turns':>5s} {'calls':>5s} {'tool_err':>8s} {'tok_in':>8s} {'tok_out':>7s} {'sec':>6s}"]

    def line(name, rs):
        n = len(rs)
        c = lambda f: sum(1 for r in rs if f(r))
        f1s = [r["f1"] for r in rs if r["f1"] is not None]
        m = lambda k: sum(r[k] for r in rs) / n
        return (f"{name:8s} {n:3d} {c(lambda r: r['outcome'] == 'correct'):7d} {c(lambda r: r['outcome'] == 'wrong'):5d} "
                f"{c(lambda r: r['outcome'] == 'abstain_unexpected'):7d} {c(lambda r: r['outcome'] == 'no_answer'):6d} "
                f"{(f'{statistics.mean(f1s):7.3f}' if f1s else '    n/a')} {m('turns'):5.1f} {m('tool_calls'):5.1f} "
                f"{m('tool_errors'):8.1f} {sum(r['usage']['prompt_tokens'] for r in rs):8d} "
                f"{sum(r['usage']['reply_tokens'] for r in rs):7d} {m('total_s'):6.1f}")

    for t in sorted(by):
        lines.append(line(t, by[t]))
    lines.append(line("all", rows))
    txt = [r for r in rows if r.get("answer_source") == "text"]
    if txt:
        lines.append(f"answers read from reply text, not from a final_answer call: {len(txt)} of {len(rows)}; "
                     f"correct among them: {sum(1 for r in txt if r['outcome'] == 'correct')} "
                     f"(under the default protocol all {len(txt)} count as no_answer)")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- the protocol of a run (Batch 114)

def sha256_text(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def tools_sha256(tools: list[dict]) -> str:
    return sha256_text(json.dumps(tools, sort_keys=True))


def protocol(args, llm, system: str, tools: list[dict]) -> dict:
    """Everything that decides how a question is run and scored, written in the result file's metadata. A file is
    resumed only under the same protocol (``protocol_clash``)."""
    return {"model": getattr(llm, "model", None), "arm": args.arm, "cap": args.cap, "max_turns": args.max_turns,
            "show_rows": args.show_rows, "show_chars": args.show_chars, "accept_text_final": args.accept_text_final,
            "max_tokens": DEFAULT_MAX_TOKENS, "python_seconds": PYTHON_SECONDS,
            "system_prompt_sha256": sha256_text(system), "tools_sha256": tools_sha256(tools)}


PROTOCOL_KEYS = ("model", "arm", "cap", "max_turns", "show_rows", "show_chars", "accept_text_final", "max_tokens",
                 "python_seconds", "system_prompt_sha256", "tools_sha256")


def protocol_clash(had: Mapping, now: Mapping) -> str:
    """The settings in which a file's metadata differs from this run, as text; empty when none does. A setting the
    file does not record is not compared (files made before Batch 114 record fewer), except ``accept_text_final``,
    whose absence means off: every file made before it was run with the reply text not read as an answer."""
    diff = []
    for k in PROTOCOL_KEYS:
        if k == "accept_text_final":
            was = bool(had.get(k, False))
        elif k in had:
            was = had[k]
        else:
            continue
        if was != now.get(k):
            diff.append(f"{k}={was!r} in the file, {now.get(k)!r} now")
    return "; ".join(diff)


# ----------------------------------------------------------------------------- main

def main(argv: list[str] | None = None, llm: AgentLLM | None = None, stores: Stores | None = None,
         desc: Mapping | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--templates")
    ap.add_argument("--ids")
    ap.add_argument("--limit", type=int, default=0, help="at most this many questions per template")
    ap.add_argument("--arm", choices=ARMS, default="plain")
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    ap.add_argument("--show-rows", type=int, default=SHOW_ROWS,
                    help="rows of a result shown to the model (default 50, the answer cap of the benchmark)")
    ap.add_argument("--show-chars", type=int, default=SHOW_CHARS,
                    help="characters of a tool result shown to the model (default 5000)")
    ap.add_argument("--accept-text-final", action="store_true",
                    help="count a reply that is nothing but a valid final_answer object written as text as the "
                         "answer (recorded per row as answer_source 'text'); off by default, which is the "
                         "protocol of every earlier result: only a final_answer call is an answer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run: keep the rows already in --out, redo rows that failed "
                         "because the model API was unreachable, and write the file after every question")
    ap.add_argument("--rerun-setup-failures", action="store_true",
                    help="with --resume: discard rows that failed before any model reply (a missing key, a rejected "
                         "model) and redo them; without it a file that holds such rows is refused")
    args = ap.parse_args(argv)

    recs = [json.loads(l) for l in Path(args.questions).read_text().splitlines() if l.strip()]
    if args.templates:
        recs = [r for r in recs if r["template"] in set(args.templates.split(","))]
    if args.ids:
        recs = [r for r in recs if r["question_id"] in set(args.ids.split(","))]
    if args.limit:
        seen: dict[str, int] = defaultdict(int)
        kept = []
        for r in recs:
            if seen[r["template"]] < args.limit:
                kept.append(r)
                seen[r["template"]] += 1
        recs = kept
    if not recs:
        print("no questions selected", file=sys.stderr)
        return 2

    if desc is None:
        from heterorag.federation.plan import Store
        from heterorag.layer1.poc_descriptors import (CONTENT_SERVICE_DESCRIPTOR, KNOWLEDGE_GRAPH_DESCRIPTOR,
                                                      USER_ACTIVITY_DESCRIPTOR)
        desc = {Store.SQL: USER_ACTIVITY_DESCRIPTOR, Store.GRAPH: KNOWLEDGE_GRAPH_DESCRIPTOR,
                Store.DOC: CONTENT_SERVICE_DESCRIPTOR}
    llm = llm or make_agent()
    stores = stores or LiveStores()
    system = build_system_prompt(desc, args.arm, args.cap, args.max_turns, show_rows=args.show_rows)
    tools = tool_definitions(args.arm, args.cap)
    print(f"agent model: {getattr(llm, 'model', '?')}   arm: {args.arm}   questions: {len(recs)}   "
          f"max turns: {args.max_turns}   cap: {args.cap}   shown: {args.show_rows} rows / {args.show_chars} chars", flush=True)

    proto = protocol(args, llm, system, tools)
    if args.resume and Path(args.out).exists():
        try:
            had = json.loads(Path(args.out).read_text()).get("meta", {})
        except ValueError:
            had = {}
        clash = protocol_clash(had, proto)
        if clash:
            print(f"refusing to resume {args.out}: it was written under another protocol ({clash}). Rows run under "
                  f"two protocols must not share a file; use another --out.", file=sys.stderr)
            return resume.EXIT_SETUP
    done = resume.load(args.out) if args.resume else {}
    done, dropped, refusal = resume.screen(done, args.out, args.rerun_setup_failures)
    if refusal:
        print(refusal, file=sys.stderr)
        return resume.EXIT_SETUP
    if dropped:
        print(f"{len(dropped)} rows in {args.out} failed before any model reply; they are discarded and redone", flush=True)
    if done:
        print(f"resuming: {len(done)} of {len(recs)} questions already have a result in {args.out}", flush=True)
    try:
        from importlib.metadata import version
        sdk = version("anthropic")
    except Exception:
        sdk = None

    def make_meta(rows):
        return {**proto, "models_returned": sorted(getattr(llm, "models_seen", []) or []),
                "sampling_sent": _sampling_sent(llm), "anthropic_sdk": sdk,
                "ollama_think": os.environ.get("HETERORAG_OLLAMA_THINK"),
                "agent_stats": getattr(llm, "stats", None),
                "agent_stats_scope": "the last process only; the counters of each question are in its row (adapter)",
                "questions_file": args.questions, "n": len(rows), "resumed_rows": len(done)}

    guard, setup, rows = resume.Guard(), resume.SetupGuard(), []
    for i, rec in enumerate(recs, 1):
        if rec["question_id"] in done:
            rows.append(done[rec["question_id"]])
            continue
        try:
            row = run_one(rec, llm, stores, system, tools, arm=args.arm, cap=args.cap, max_turns=args.max_turns,
                          show_rows=args.show_rows, show_chars=args.show_chars,
                          accept_text_final=args.accept_text_final)
        except Exception as ex:
            row = {"question_id": rec["question_id"], "template": rec["template"], "class": rec.get("class"),
                   "split": rec["split"], "stratum": rec.get("stratum"), "text": rec["text"], "arm": args.arm,
                   "outcome": "no_answer", "precision": None, "recall": None, "f1": None,
                   "outcome_classify": "abstain_unexpected", "answer_digest": {"type": "abstain", "reason": "crash"},
                   "answer_repeats": 0, "answer_kind": None,
                   "stop": "error", "reason": f"crash: {type(ex).__name__}: {ex}", "turns": 0, "tool_calls": 0,
                   "tool_errors": 0, "usage": {"prompt_tokens": 0, "reply_tokens": 0, "calls": 0, "seconds": 0.0},
                   "rows_read": 0, "store_ms": 0.0, "total_s": 0.0}
            if resume.is_infra_exception(ex):
                row["infra"] = True
        rows.append(row)
        tag = f"  [infrastructure failure: not a result] {str(row.get('reason') or '')[:240]}" if row.get("infra") else ""
        print(f"[{i}/{len(recs)}] {row['question_id']:9s} {row['outcome']:18s} turns={row['turns']} "
              f"calls={row['tool_calls']} stop={row['stop']}{tag}", flush=True)
        later = resume.pending(recs, done, i)               # finished earlier, not reached yet: keep them in the file
        if args.resume or row.get("infra"):
            resume.save(args.out, make_meta(rows + later), rows + later, complete=False)
        if guard.add(row):
            kept = [r for r in rows if not r.get("infra")] + later
            resume.save(args.out, make_meta(kept), kept, complete=False)
            print(f"\nstopped: {guard.n} infrastructure failures in a row (the model API is unreachable). "
                  f"{len(kept)} of {len(recs)} results are saved in {args.out}; start again with --resume.",
                  file=sys.stderr)
            return resume.EXIT_INTERRUPTED
        if setup.add(row):
            kept = [r for r in rows[:-setup.n] if not r.get("infra")] + later
            resume.save(args.out, make_meta(kept), kept, complete=False)
            print(setup.stop_message(rows, len(recs), args.out), file=sys.stderr)
            return resume.EXIT_SETUP

    finished = resume.is_complete(rows, len(recs))
    resume.save(args.out, make_meta(rows), rows, complete=finished)
    if not finished:
        print(f"\n{sum(1 for r in rows if r.get('infra'))} question(s) failed because the model API was unreachable; "
              f"start again with --resume.", file=sys.stderr)
    print("\n" + summarise(rows))
    print(f"\nrows written to {args.out}")
    return 0 if finished else resume.EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
