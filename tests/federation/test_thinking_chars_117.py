"""Batch 117: reasoning text recorded per call, per row and per run (characters), the leak mark of a thinking-off
run, the setup-table line, the refusal of a leaked file as the trigger source, and the agent sheet's label line."""
import json
from types import SimpleNamespace as NS

import pytest

from benchmark_v2 import case_sheets as cs
from benchmark_v2 import run_slice
from benchmark_v2 import thinking_set as ts
from heterorag.federation.llm_config import MeteredProvider, Usage
from heterorag.llm_provider import LLM_USAGE, LLMProvider, LLMResponse, OllamaProvider, RetryingProvider
from tests.benchmark_v2.test_questions import world  # noqa: F401  (fixture)
from tests.benchmark_v2.test_thinking_116b import OFF_META, off_rows
from tests.federation.test_reference_and_validation import records_for
from tests.federation.test_run_slice import federation_for


class Reply:
    """A fake Ollama client returning one reply, as a dict or as an object with attributes."""

    def __init__(self, content, thinking=None, as_object=False):
        self.content, self.thinking, self.as_object = content, thinking, as_object

    def chat(self, **kw):
        msg = {"content": self.content, **({} if self.thinking is None else {"thinking": self.thinking})}
        r = {"message": msg, "prompt_eval_count": 10, "eval_count": 5, "done_reason": "stop"}
        if self.as_object:
            return NS(message=NS(content=self.content, thinking=self.thinking), prompt_eval_count=10, eval_count=5,
                      done_reason="stop")
        return r


def complete(content, thinking=None, as_object=False, strip_think=True):
    p = OllamaProvider("m", client=Reply(content, thinking, as_object), num_ctx=32768, timeout=600,
                       strip_think=strip_think)
    return p.complete("q", max_tokens=100)


@pytest.mark.parametrize("as_object", [False, True])
def test_the_thinking_field_is_counted_in_characters_and_not_kept(as_object):
    r = complete("391", thinking="x" * 420, as_object=as_object)
    assert (r.text, r.thinking_chars) == ("391", 420)
    assert "x" not in r.text


@pytest.mark.parametrize("as_object", [False, True])
def test_no_thinking_field_counts_zero(as_object):
    assert complete("391", as_object=as_object).thinking_chars == 0
    assert complete("391", thinking="", as_object=as_object).thinking_chars == 0


def test_an_inline_think_block_is_counted_with_the_field_and_stripped():
    r = complete("<think>abcde</think>391<think>fg</think>", thinking="xyz")
    assert (r.text, r.thinking_chars) == ("391", 3 + 5 + 2)
    kept = complete("<think>abcde</think>391", strip_think=False)
    assert kept.thinking_chars == 5 and "<think>" in kept.text           # counted even when the text keeps it


class Inner(LLMProvider):
    def __init__(self, chars):
        self.chars, self.model = list(chars), "m"

    def complete(self, prompt, *, max_tokens=512, temperature=0.0):
        return LLMResponse("ok", 3, 2, "m", thinking_chars=self.chars.pop(0))


def test_the_meter_sums_characters_and_counts_the_calls_that_thought():
    m = MeteredProvider(Inner([0, 7, 0, 5]), role="planner")
    for _ in range(4):
        m.call("p")
    t = m.total
    assert (t.calls, t.thinking_calls, t.thinking_chars) == (4, 2, 12)
    d = t.to_dict()
    assert (d["thinking_calls"], d["thinking_chars"]) == (2, 12)
    assert (Usage(thinking_chars=1, thinking_calls=1) + Usage(thinking_chars=2, thinking_calls=1)).thinking_chars == 3
    assert (Usage(thinking_chars=1, thinking_calls=1) + Usage(thinking_chars=2, thinking_calls=1)).thinking_calls == 2


def test_the_process_meter_adds_characters_through_the_retry_wrapper():
    before = LLM_USAGE.snapshot()
    RetryingProvider(Inner([9])).complete("p")
    assert LLM_USAGE.delta(LLM_USAGE.snapshot(), before)["thinking_chars"] == 9


def test_a_row_records_its_calls_and_thinking(world, monkeypatch):
    rec = records_for(world, ["P01"], per=1)[0]
    row = run_slice.run_one(rec, federation_for(rec, json.dumps({"steps": rec["plan"]})))
    assert (row["llm_calls"], row["thinking_calls"], row["thinking_chars"]) == (3, 0, 0)
    # every reply carries 4 characters of reasoning: one planner call and two translator calls, summed over roles
    from tests.federation.test_planner_translator import Scripted
    real = Scripted.complete
    monkeypatch.setattr(Scripted, "complete", lambda self, *a, **k: LLMResponse(
        **{**real(self, *a, **k).__dict__, "thinking_chars": 4}))
    row = run_slice.run_one(rec, federation_for(rec, json.dumps({"steps": rec["plan"]})))
    assert (row["llm_calls"], row["thinking_calls"], row["thinking_chars"]) == (3, 3, 12)
    assert (row["usage"]["planner"]["thinking_calls"], row["usage"]["translator"]["thinking_calls"]) == (1, 2)


def rows_with(*calls):
    return [{"question_id": f"Q{i}", "llm_calls": n, "thinking_calls": k, "thinking_chars": c}
            for i, (n, k, c) in enumerate(calls)]


def test_the_run_meta_sums_the_rows_and_marks_a_leak_only_when_thinking_was_set_off():
    rows = rows_with((3, 0, 0), (2, 1, 40))
    m = run_slice.thinking_meta(rows, "false")
    assert (m["llm_calls"], m["thinking_calls"], m["thinking_chars"]) == (5, 1, 40)
    assert m["thinking_off_leak"] and m["thinking_recorded"]
    assert run_slice.thinking_meta(rows, "FALSE")["thinking_off_leak"]                  # case-insensitive
    for think in (None, "true", "high"):
        assert not run_slice.thinking_meta(rows, think)["thinking_off_leak"]
    assert not run_slice.thinking_meta(rows_with((3, 0, 0), (2, 0, 0)), "false")["thinking_off_leak"]


def test_rows_without_counts_are_reported_as_not_recorded_but_a_crash_row_is_not_held_against_the_run():
    old = [{"question_id": "Q0"}] + rows_with((3, 0, 0))
    assert not run_slice.thinking_meta(old, "false")["thinking_recorded"]
    crash = [{"question_id": "Q9", "reason": "crash: RuntimeError: x"}] + rows_with((3, 0, 0))
    assert run_slice.thinking_meta(crash, "false")["thinking_recorded"]


def test_the_setup_line_says_off_on_x_of_y_calls_and_warns_on_a_leak():
    ok = run_slice.thinking_line(run_slice.thinking_meta(rows_with((3, 0, 0), (2, 0, 0)), "false"))
    assert ok.startswith("thinking: off on 5 of 5 model calls; 0 returned reasoning text (0 characters)")
    assert "WARNING" not in ok
    leak = run_slice.thinking_line(run_slice.thinking_meta(rows_with((3, 0, 0), (2, 1, 40)), "false"))
    assert "off on 4 of 5 model calls; 1 returned reasoning text (40 characters)" in leak
    assert "WARNING" in leak and "no rerun, no setting change" in leak


def test_a_leaked_thinking_off_file_is_refused_as_the_trigger_source(tmp_path):
    p = tmp_path / "off.json"
    p.write_text(json.dumps({"meta": {**OFF_META, "thinking_off_leak": True, "thinking_calls": 2}, "rows": off_rows()}))
    with pytest.raises(ts.InputError, match="2 calls returned reasoning text"):
        ts.load_off(str(p))
    p.write_text(json.dumps({"meta": {**OFF_META, "thinking_off_leak": False}, "rows": off_rows()}))
    assert ts.load_off(str(p))


def test_the_agent_sheet_shows_no_label_the_agent_did_not_give(tmp_path):
    rec = {"question_id": "Q1", "template": "D05", "text": "Which questions ...", "answer_type": "ids",
           "gold": [1, 2], "plan": [{"id": "a", "op": "retrieve", "store": "doc", "question": "q"}]}
    row = {"question_id": "Q1", "template": "D05", "arm": "python", "outcome": "wrong", "got": [1, 2, 3],
           "transcript": [{"tool": "es", "input_full": {"body": {"query": {"wildcard": {"title": "*x*"}}}}}]}
    s = cs.agent_sheet("S001", row, rec)
    assert ("System label: none given (the agent gives no label; its answer is scored as a complete answer)"
            in s)
    assert "System label: exact" not in s
