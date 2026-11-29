"""Batch 116 (build item 7): the reply bonus, the context guard that counts the reply limit, limit stops, the
provider settings in the run metadata, the context-margin script and the thinking probe."""
import json
from types import SimpleNamespace as NS

import pytest

from benchmark_v2 import context_margin, ollama_think_probe, run_slice
from heterorag.federation import llm_config as lc
from heterorag.federation.llm_config import MeteredProvider, Usage
from heterorag.llm_provider import ContextWindowError, LLMResponse, OllamaProvider, RetryingProvider
from tests.benchmark_v2.test_questions import world  # noqa: F401  (fixture)
from tests.federation.test_reference_and_validation import records_for
from tests.federation.test_run_slice import federation_for


class FakeOllama:
    def __init__(self, done_reason="stop", eval_count=7):
        self.calls, self.done_reason, self.eval_count = [], done_reason, eval_count

    def chat(self, **kw):
        self.calls.append(kw)
        return {"message": {"content": "SELECT 1"}, "prompt_eval_count": 11, "eval_count": self.eval_count,
                "done_reason": self.done_reason}


def ollama(num_ctx=1000, **kw):
    c = FakeOllama(**kw)
    return OllamaProvider("m", client=c, num_ctx=num_ctx, timeout=600), c


# ------------------------------------------------------------------ the reply bonus

def test_the_reply_bonus_is_zero_unless_set_and_refuses_anything_but_a_whole_number():
    assert lc.reply_bonus({}) == 0 and lc.reply_bonus({"HETERORAG_REPLY_BONUS": ""}) == 0
    assert lc.reply_bonus({"HETERORAG_REPLY_BONUS": "4000"}) == 4000
    for bad in ("-1", "4k", "1.5"):
        with pytest.raises(ValueError):
            lc.reply_bonus({"HETERORAG_REPLY_BONUS": bad})
    assert (lc.PLANNER_REPLY_LIMIT, lc.TRANSLATOR_REPLY_LIMIT) == (2000, 1500)


@pytest.mark.parametrize("bonus,want", [(None, (2000, 1500)), ("4000", (6000, 5500))])
def test_the_run_builds_both_roles_with_the_bonus_added(monkeypatch, bonus, want):
    from tests.federation.test_planner_translator import metered
    monkeypatch.setattr(lc, "make_provider", lambda model, role: metered(["{}"])[0])
    monkeypatch.setattr("heterorag.federation.clients.live_clients", lambda env: {})
    env = {} if bonus is None else {"HETERORAG_REPLY_BONUS": bonus}
    fed, _ = run_slice.build_federation(env)
    s = fed.provider_settings()
    assert (s["planner"]["max_tokens"], s["translator"]["max_tokens"]) == want


# ------------------------------------------------------------------ the context guard counts the reply

def test_the_guard_counts_the_reply_limit_and_refuses_without_sending():
    p, c = ollama(num_ctx=1000)                      # bound 900 tokens; 2,000 characters estimate 667 tokens
    p.complete("x" * 2000, max_tokens=200)           # 667 + 200 = 867: sent
    assert len(c.calls) == 1
    with pytest.raises(ContextWindowError):          # 667 + 300 = 967: refused (the prompt alone would pass)
        p.complete("x" * 2000, max_tokens=300)
    assert len(c.calls) == 1 and p.context_refusals == 1


def test_a_refused_call_is_not_retried():
    p, c = ollama(num_ctx=100)
    r = RetryingProvider(p, max_retries=8, sleep=lambda s: None)
    with pytest.raises(ContextWindowError):
        r.complete("x" * 600, max_tokens=10)
    assert p.context_refusals == 1 and c.calls == []


# ------------------------------------------------------------------ limit stops

def test_a_reply_cut_at_the_limit_is_a_limit_stop_in_the_usage():
    p, _ = ollama(num_ctx=None, done_reason="length")
    resp = p.complete("q", max_tokens=5)
    assert resp.stop_reason == "length" and resp.hit_limit
    _, u = MeteredProvider(p, "planner").call("q", max_tokens=5)
    assert (u.limit_stops, u.max_prompt_tokens) == (1, 11)
    assert not LLMResponse("x", stop_reason="end_turn").hit_limit and LLMResponse("x", stop_reason="max_tokens").hit_limit
    total = Usage(1, 10, 1, 0, 0.0, 1, 10) + Usage(1, 30, 1, 0, 0.0, 1, 30) + Usage(1, 5, 1, 0, 0.0, 0, 5)
    assert (total.limit_stops, total.max_prompt_tokens, total.prompt_tokens) == (2, 30, 45)
    assert total.to_dict()["limit_stops"] == 2 and total.to_dict()["max_prompt_tokens"] == 30


def test_the_anthropic_provider_records_its_stop_reason(monkeypatch):
    from heterorag.llm_provider import AnthropicProvider
    resp = NS(content=[NS(type="text", text="ok")], stop_reason="max_tokens", model="m",
              usage=NS(input_tokens=3, output_tokens=2, output_tokens_details=None))
    p = AnthropicProvider.__new__(AnthropicProvider)
    p.model, p._client = "m", NS(messages=NS(create=lambda **kw: resp))
    p._temperature_ok = {}
    out = p.complete("q", max_tokens=10)
    assert out.stop_reason == "max_tokens" and out.hit_limit


def test_a_row_carries_its_limit_stops_and_a_crash_row_its_context_refusal(world, tmp_path):
    rec = records_for(world, ["P01"], per=1)[0]
    row = run_slice.run_one(rec, federation_for(rec, json.dumps({"steps": rec["plan"]})))
    assert row["limit_stops"] == 0 and row["usage"]["planner"]["max_prompt_tokens"] >= 0
    qf = tmp_path / "q.jsonl"
    qf.write_text(json.dumps(rec))

    class Refused:
        def answer(self, text):
            raise ContextWindowError("would not fit")

    out = tmp_path / "o.json"
    run_slice.main(["--questions", str(qf), "--out", str(out)], federation=Refused())
    data = json.loads(out.read_text())
    assert data["rows"][0]["context_refusal"] is True and data["meta"]["context_refusals"] == 1
    assert data["meta"]["limit_stops"] == 0 and data["meta"]["reply_bonus"] == "0"


# ------------------------------------------------------------------ the provider settings

def test_provider_settings_read_the_chain():
    p, _ = ollama(num_ctx=32768)
    s = lc.provider_settings(MeteredProvider(RetryingProvider(p, max_retries=1), "planner"))
    assert s == {"max_retries": 1, "ollama_timeout": 600, "num_ctx": 32768, "context_refusals": 0}
    hosted = lc.provider_settings(MeteredProvider(RetryingProvider(NS(), max_retries=8), "planner"))
    assert hosted == {"max_retries": 8, "ollama_timeout": None, "num_ctx": None, "context_refusals": None}


def test_the_metadata_shows_the_providers_settings(world, tmp_path):
    rec = records_for(world, ["P01"], per=1)[0]
    qf = tmp_path / "q.jsonl"
    qf.write_text(json.dumps(rec))
    out = tmp_path / "o.json"
    run_slice.main(["--questions", str(qf), "--out", str(out)],
                   federation=federation_for(rec, json.dumps({"steps": rec["plan"]})))
    prov = json.loads(out.read_text())["meta"]["providers"]
    assert prov["planner"]["max_tokens"] == 2000 and prov["translator"]["max_tokens"] == 1500


# ------------------------------------------------------------------ the context margin

def pipeline_file(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text(json.dumps({"meta": {}, "rows": rows}))
    return str(p)


def test_the_margin_uses_the_largest_prompt_and_says_when_it_is_only_an_upper_bound(tmp_path):
    old = pipeline_file(tmp_path, "old.json", [
        {"usage": {"planner": {"calls": 1, "prompt_tokens": 4000}, "translator": {"calls": 3, "prompt_tokens": 4700}}},
        {"usage": {"planner": {"calls": 1, "prompt_tokens": 3000}, "translator": {"calls": 1, "prompt_tokens": 1200}}}])
    new = pipeline_file(tmp_path, "new.json", [
        {"usage": {"planner": {"calls": 2, "prompt_tokens": 9000, "max_prompt_tokens": 5000},
                   "translator": {"calls": 2, "prompt_tokens": 2000, "max_prompt_tokens": 1100}}}])
    rows = context_margin.margins([old, new])
    by = {(r["file"].split("/")[-1], r["role"], r["limits"]): r for r in rows}
    p = by[("old.json", "planner", "registered")]
    assert (p["largest_prompt"], p["kind"], p["prompt_plus_reply"]) == (4000, "exact", 6000)
    t = by[("old.json", "translator", "thinking-on")]
    assert (t["largest_prompt"], t["kind"], t["reply_limit"]) == (4700, "upper bound", 5500)
    assert t["margin"] == pytest.approx(0.9 * 32768 - 10200)
    assert t["headroom_factor"] == pytest.approx((0.9 * 32768 - 5500) / 4700)
    n = by[("new.json", "planner", "thinking-on")]
    assert (n["largest_prompt"], n["kind"]) == (5000, "exact")


def test_the_margin_refuses_an_agent_file_and_prints_the_smallest_margins(tmp_path, capsys):
    agent = pipeline_file(tmp_path, "a.json", [{"arm": "python", "usage": {"prompt_tokens": 1, "reply_tokens": 1}}])
    assert context_margin.main([agent]) == 2
    f = pipeline_file(tmp_path, "p.json", [{"usage": {"planner": {"calls": 1, "prompt_tokens": 4000},
                                                     "translator": {"calls": 1, "prompt_tokens": 4000}}}])
    assert context_margin.main([f]) == 0
    out = capsys.readouterr().out
    assert "Smallest margin, registered limits: 23,491" in out and "Smallest margin, thinking-on limits: 19,491" in out


# ------------------------------------------------------------------ the thinking probe

def test_the_probe_sends_thinking_on_with_the_small_limit_and_reads_a_limit_stop():
    calls = []

    class C:
        def chat(self, **kw):
            calls.append(kw)
            return {"message": {"thinking": "first add 2 hours", "content": ""}, "done_reason": "length",
                    "eval_count": 64, "prompt_eval_count": 40}
    out = ollama_think_probe.probe(C(), "gemma4:31b", 64)
    assert calls[0]["think"] is True and calls[0]["options"]["num_predict"] == 64
    assert calls[0]["options"]["temperature"] == 0
    assert out["done_reason"] == "length" and "counted inside num_predict" in out["reading"]


def test_the_probe_reads_long_thinking_within_the_limit_as_not_counted():
    class C:
        def chat(self, **kw):
            return {"message": {"thinking": "t" * 1000, "content": "6:15 pm"}, "done_reason": "stop",
                    "eval_count": 10, "prompt_eval_count": 40}
    assert "not counted" in ollama_think_probe.probe(C(), "m", 64)["reading"]
