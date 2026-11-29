"""Batch 114: what an agent result file records (protocol, sampling, the answer in the pipeline's terms), the resume
check on the protocol, and the pin of the Python arm's prompt and tools to the CP1b runs."""
import json
from types import SimpleNamespace as NS

from benchmark_v2 import agent_baseline as ab
from benchmark_v2.agent_baseline import AgentResult
from benchmark_v2.ambiguity import match
from benchmark_v2.run_slice import answer_digest as pipeline_digest
from heterorag.federation.answer import Answer
from tests.benchmark_v2.test_agent_baseline import C, Scripted, Stores, T, final_set, ids, records
from tests.benchmark_v2.test_ollama import agent as ollama_agent, msg
from tests.federation.fake_descriptors import DESCRIPTORS


def res(kind="set", values=(), number=None, stop="answered", reason=""):
    return AgentResult(kind=kind, values=list(values), number=number, stop=stop, reason=reason)


# ------------------------------------------------------------------ sampling actually sent

def test_anthropic_agent_sends_no_sampling_field_and_says_so():
    resp = NS(content=[NS(type="text", text="x")], usage=NS(input_tokens=1, output_tokens=1), stop_reason="end_turn",
              model="m")
    sent = {}
    client = NS(messages=NS(create=lambda **kw: sent.update(kw) or resp))
    a = ab.AnthropicAgent(model="m", client=client)
    assert a.sampling_sent() == "none"
    a.turn("sys", [{"role": "user", "content": "q"}], [], 100)
    assert not {"temperature", "top_p", "top_k"} & set(sent) and a.sampling_sent() == "model_default"


def test_ollama_agent_sends_no_temperature_and_says_so():
    a, c = ollama_agent(msg("done"))
    assert a.sampling_sent() == "none"
    a.turn("sys", [{"role": "user", "content": "q"}], [], 100)
    assert "temperature" not in c.calls[0]["options"] and "temperature" not in c.calls[0]
    assert a.sampling_sent() == "model_default"


# ------------------------------------------------------------------ the protocol in the metadata and on resume

def run_cli(tmp_path, extra=(), llm=None, out=None):
    q = tmp_path / "q.jsonl"
    q.write_text("\n".join(json.dumps(r) for r in records()))
    out = out or tmp_path / "o.json"
    code = ab.main(["--questions", str(q), "--out", str(out), "--arm", "python", *extra],
                   llm=llm or Scripted([T(final_set(1, 2)), T(final_set(9))]), stores=Stores(), desc=DESCRIPTORS)
    return code, out


def test_the_metadata_records_the_whole_protocol(tmp_path):
    code, out = run_cli(tmp_path)
    meta = json.loads(out.read_text())["meta"]
    assert code == 0
    assert {k: meta[k] for k in ("max_tokens", "python_seconds", "accept_text_final")} == \
        {"max_tokens": 4096, "python_seconds": 30, "accept_text_final": False}
    system = ab.build_system_prompt(DESCRIPTORS, "python", 10_000, 10)
    assert meta["system_prompt_sha256"] == ab.sha256_text(system)
    assert meta["tools_sha256"] == ab.tools_sha256(ab.tool_definitions("python", 10_000))
    assert meta["sampling_sent"] == "none"              # the scripted model records no sampling
    assert set(ab.PROTOCOL_KEYS) <= set(meta)


def test_resume_is_refused_when_any_protocol_setting_differs(tmp_path, capsys):
    _, out = run_cli(tmp_path)
    meta = json.loads(out.read_text())["meta"]
    for key, bad in (("show_rows", 100), ("system_prompt_sha256", "0" * 64), ("model", "other"), ("max_tokens", 8000)):
        data = json.loads(out.read_text())
        data["meta"] = {**meta, key: bad}
        data["complete"] = False
        out.write_text(json.dumps(data))
        code, _ = run_cli(tmp_path, ["--resume"], llm=Scripted([]), out=out)
        assert code == 78 and key in capsys.readouterr().err


def test_resume_under_the_same_protocol_and_of_an_older_file_goes_ahead(tmp_path):
    _, out = run_cli(tmp_path)
    assert run_cli(tmp_path, ["--resume"], llm=Scripted([]), out=out)[0] == 0
    old = {"meta": {"arm": "python", "cap": 10_000}, "rows": [], "complete": False}   # recorded before Batch 114
    out.write_text(json.dumps(old))
    assert run_cli(tmp_path, ["--resume"], out=out)[0] == 0


def test_protocol_clash_reads_a_missing_text_answer_flag_as_off():
    now = {"accept_text_final": True}
    assert "accept_text_final" in ab.protocol_clash({}, now)
    assert ab.protocol_clash({"accept_text_final": True}, now) == ""


# ------------------------------------------------------------------ the answer in the pipeline's terms

def test_a_set_answer_is_digested_on_its_distinct_items_like_the_pipeline_digests_a_set():
    a = ab.answer_digest(res(values=["7", 3, 3.0, " 12 ", 7]))
    assert a == pipeline_digest(Answer("ids", [3, 7, 12]))
    assert ab.repeats(res(values=["7", 3, 3.0, " 12 ", 7])) == 2 and ab.repeats(res(values=[1, 2])) == 0


def test_ranked_scalar_abstention_no_answer_and_wrong_kinds():
    assert ab.answer_digest(res("ranked", [2, 1, 2]))["head"] == [2, 1, 2]
    assert ab.answer_digest(res("number", number=4.0)) == {"type": "scalar", "value": 4}
    assert ab.answer_digest(res("abstain", reason="cannot"))["type"] == "abstain"
    assert ab.answer_digest(res(None, stop="max_turns")) == {"type": "abstain", "reason": "no_answer: max_turns"}
    assert ab.answer_digest(res("number", number=None)) == {"type": "invalid", "kind": "number"}
    assert ab.answer_digest(res("list", [1])) == {"type": "invalid", "kind": "list"}
    assert ab.as_answer(res("number", number=3), "ids") is None and ab.as_answer(res("set", [3]), "scalar") is None


def test_the_ambiguity_rule_reads_an_agent_row_as_it_reads_a_pipeline_row():
    rec = {"answer_type": "ids", "gold": [1, 2, 3], "alt_golds": {"exclusive": [1, 2]},
           "alt_differs": {"exclusive": True}}
    row = {"answer_digest": ab.answer_digest(res(values=["2", 1, 1]))}
    assert match(row, rec) == "exclusive"
    assert match({"answer_digest": ab.answer_digest(res(values=[1]))}, rec) is None


def test_every_row_carries_both_outcomes_the_digest_and_the_repeat_count(tmp_path):
    llm = Scripted([T(final_set(1, 2, 2)), T(final_set(9))])
    _, out = run_cli(tmp_path, llm=llm)
    dev, test = json.loads(out.read_text())["rows"]
    assert (dev["outcome"], dev["outcome_classify"], dev["answer_repeats"]) == ("wrong", "correct", 1)
    assert dev["answer_digest"]["size"] == 2 and test["outcome_classify"] == "correct"


def test_a_crashed_question_carries_the_same_fields(tmp_path, monkeypatch):
    def crash(*a, **k):
        raise ValueError("boom")
    monkeypatch.setattr(ab, "run_agent", crash)          # a crash of the harness itself, outside the model loop
    _, out = run_cli(tmp_path, llm=Scripted([]))
    row = json.loads(out.read_text())["rows"][0]
    assert row["reason"].startswith("crash:")
    assert (row["outcome"], row["outcome_classify"], row["answer_digest"]["type"], row["answer_repeats"]) == \
        ("no_answer", "abstain_unexpected", "abstain", 0)


# ------------------------------------------------------------------ the harness the agent arm runs under

def test_the_python_arm_prompt_and_tools_are_those_of_the_cp1b_runs():
    """The registered agent arm runs with the harness settings of the cp1b Python agent runs (decision 10 of
    2026-11-15). The system prompt and the tool definitions at the defaults hash to the values of commit 6371669,
    from which those runs were made (checked 2026-11-29). A change to either fails here before it reaches a run."""
    from heterorag.federation.plan import Store
    from heterorag.layer1.poc_descriptors import (CONTENT_SERVICE_DESCRIPTOR, KNOWLEDGE_GRAPH_DESCRIPTOR,
                                                  USER_ACTIVITY_DESCRIPTOR)
    desc = {Store.SQL: USER_ACTIVITY_DESCRIPTOR, Store.GRAPH: KNOWLEDGE_GRAPH_DESCRIPTOR,
            Store.DOC: CONTENT_SERVICE_DESCRIPTOR}
    system = ab.build_system_prompt(desc, "python", ab.CAP, ab.DEFAULT_MAX_TURNS, show_rows=ab.SHOW_ROWS)
    assert ab.sha256_text(system) == ab.CP1B_PYTHON_ARM["system_prompt_sha256"]
    assert ab.tools_sha256(ab.tool_definitions("python", ab.CAP)) == ab.CP1B_PYTHON_ARM["tools_sha256"]
    assert (ab.CAP, ab.DEFAULT_MAX_TURNS, ab.SHOW_ROWS, ab.SHOW_CHARS, ab.DEFAULT_MAX_TOKENS, ab.PYTHON_SECONDS) == \
        (10_000, 10, 50, 5000, 4096, 30)
