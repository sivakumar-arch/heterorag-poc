"""Batch 115: ``agent_compare`` (the registered agent comparison) and agent case sheets, on synthetic files."""
import json

import pytest

from benchmark_v2 import agent_baseline as ab
from benchmark_v2 import agent_compare as ac
from benchmark_v2 import case_sheets as cs
from benchmark_v2.agent_baseline import AgentResult
from benchmark_v2.dev_pass import exact_interval, sign_test
from benchmark_v2.run_slice import answer_digest
from heterorag.federation.answer import Answer

PLAN = [{"id": "a", "op": "retrieve", "store": "sql", "question": "users"}]


def rec(qid, template="H3", gold=(1, 2), at="ids", **kw):
    return {"question_id": qid, "template": template, "answer_type": at, "gold": list(gold) if at != "scalar" else gold,
            "text": f"question {qid}?", "plan": PLAN, **kw}


def prow(qid, outcome, answer=(1, 2), template="H3", pt=100, rt=10):
    return {"question_id": qid, "template": template, "outcome": outcome, "plan": {"steps": PLAN},
            "answer_digest": answer_digest(Answer("ids", sorted(answer))), "step_records": [],
            "usage": {"planner": {"prompt_tokens": pt, "reply_tokens": rt},
                      "translator": {"prompt_tokens": pt, "reply_tokens": rt}}}


def arow(qid, r, res, template="H3", pt=1000, rt=50, **kw):
    """An agent row of Batch 114 or later, made as run_one makes it."""
    return {"question_id": qid, "template": template, "arm": "python", "text": f"question {qid}?",
            **ab.score(r, res), "outcome_classify": ab.classify_as_pipeline(r, res),
            "answer_digest": ab.answer_digest(res), "answer_repeats": ab.repeats(res), "stop": res.stop,
            "usage": {"prompt_tokens": pt, "reply_tokens": rt}, "transcript": [], **kw}


def ans(*vals, kind="set"):
    return AgentResult(kind=kind, values=list(vals), stop="answered")


A_META = {"model": "claude-haiku-5-5", "complete": True, **ac.REGISTERED}
P_META = {"planner_model": "claude-haiku-5-5", "translator_model": "claude-haiku-5-5", "complete": True}


def write(tmp_path, name, meta, rows):
    p = tmp_path / name
    p.write_text(json.dumps({"meta": meta, "rows": rows}))
    return str(p)


def qfile(tmp_path, recs):
    p = tmp_path / "q.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs))
    return str(p)


def run(tmp_path, recs, prows, arows, a_meta=A_META, p_meta=P_META, extra=()):
    return ac.main(["--pipeline", write(tmp_path, "p.json", p_meta, prows), "--agent",
                    write(tmp_path, "a.json", a_meta, arows), "--questions", qfile(tmp_path, recs),
                    "--out", str(tmp_path / "out.json"), *extra])


# ------------------------------------------------------------------ the refusals

def base(tmp_path):
    r = rec("Q1")
    return [r], [prow("Q1", "correct")], [arow("Q1", r, ans(1, 2))]


@pytest.mark.parametrize("change,needle", [
    (lambda pm, am, pr, ar: am.update(complete=False), "not complete"),
    (lambda pm, am, pr, ar: ar[0].update(infra=True), "not complete"),
    (lambda pm, am, pr, ar: ar[0].update(question_id="Q9"), "different questions"),
    (lambda pm, am, pr, ar: am.update(model="claude-sonnet-5-5"), "agent model"),
    (lambda pm, am, pr, ar: pm.update(translator_model="other"), "translator_model"),
    (lambda pm, am, pr, ar: pm.pop("planner_model"), "no planner model"),
    (lambda pm, am, pr, ar: am.update(show_rows=100), "show_rows"),
    (lambda pm, am, pr, ar: am.update(system_prompt_sha256="0" * 64), "system_prompt_sha256"),
    (lambda pm, am, pr, ar: am.update(accept_text_final=True), "accept_text_final"),
    (lambda pm, am, pr, ar: am.pop("tools_sha256"), "does not record tools_sha256"),
])
def test_what_the_comparison_refuses(tmp_path, capsys, change, needle):
    recs, prows, arows = base(tmp_path)
    pm, am = dict(P_META), dict(A_META)
    change(pm, am, prows, arows)
    assert run(tmp_path, recs, prows, arows, a_meta=am, p_meta=pm) == ac.EXIT_INPUT
    assert needle in capsys.readouterr().err


def test_an_older_agent_file_is_read_with_the_flag_and_what_it_lacks_is_listed(tmp_path, capsys):
    recs, prows, arows = base(tmp_path)
    old = {k: v for k, v in A_META.items() if k not in ("max_tokens", "python_seconds", "system_prompt_sha256",
                                                        "tools_sha256", "accept_text_final")}
    assert run(tmp_path, recs, prows, arows, a_meta=old, extra=["--allow-unrecorded-protocol"]) == 0
    out = capsys.readouterr().out
    assert "does not record: accept_text_final, max_tokens, python_seconds, system_prompt_sha256, tools_sha256" in out


# ------------------------------------------------------------------ scoring by classify, the agent scorer beside

def test_a_repeated_item_is_correct_under_classify_and_counted_as_a_scorer_disagreement():
    r = rec("Q1")
    qs = ac.per_question([prow("Q1", "correct")], [arow("Q1", r, ans(1, 2, 2))], {"Q1": r})
    assert qs["Q1"]["agent"]["group"] == "correct" and qs["Q1"]["agent"]["scorer_group"] == "silent"
    assert ac.scorer_disagreements(qs) == [{"question_id": "Q1", "classify": "correct", "agent_scorer": "silent",
                                            "repeats": 1}]


def test_an_older_agent_row_is_read_back_from_the_final_answer_call_or_counted_as_not_recovered():
    r = rec("Q1")
    row = {"question_id": "Q1", "template": "H3", "arm": "python", "outcome": "wrong", "stop": "answered",
           "usage": {"prompt_tokens": 1, "reply_tokens": 1},
           "transcript": [{"tool": "final_answer", "input": json.dumps({"kind": "set", "values": [2, 1, 1]})}]}
    assert ac.agent_view(row, r)[0] == "correct" and not ac.agent_view(row, r)[2]
    cut = {**row, "transcript": [{"tool": "final_answer", "input": '{"kind": "set", "values": [2, 1, 1...'}]}
    assert ac.agent_view(cut, r) == ("wrong", cut, True)
    none = {**row, "stop": "max_turns", "outcome": "no_answer", "transcript": []}
    assert ac.agent_view(none, r)[0] == "abstain_unexpected"


def test_silent_is_counted_after_the_ambiguity_rule_with_the_raw_count_beside():
    r = rec("Q1", template="H2", gold=(1, 2, 3), alt_golds={"exclusive": [1, 2]}, alt_differs={"exclusive": True})
    qs = ac.per_question([prow("Q1", "wrong", answer=(1, 2), template="H2")],
                         [arow("Q1", r, ans(2, 1), template="H2")], {"Q1": r})
    for s in ("pipeline", "agent"):
        t = ac.rates(qs, ["Q1"], s)
        assert (t["silent_raw"]["k"], t["silent"]["k"], t["ambiguity"]) == (1, 0, 1)


# ------------------------------------------------------------------ rates, strata, cost

def test_rates_per_shape_and_stratum_with_exact_intervals_and_cost_in_tokens_first():
    recs = [rec("H1-1", "H1", gold=3, at="scalar"), rec("S1-1", "S1"), rec("N-1", "D01E", gold=(), control="N1")]
    prows = [prow("H1-1", "correct", template="H1"), prow("S1-1", "partial_valid", template="S1"),
             prow("N-1", "correct", answer=(), template="D01E")]
    arows = [arow("H1-1", recs[0], AgentResult(kind="number", number=4, stop="answered"), template="H1"),
             arow("S1-1", recs[1], ans(1, 2), template="S1"), arow("N-1", recs[2], ans(), template="D01E")]
    res = ac.analyse(prows, arows, {r["question_id"]: r for r in recs})
    t = res["table"]
    assert list(t) == ["shape D01E", "shape H1", "shape S1", "FC-O", "FC-A", "FC", "N1", "all"]
    assert t["FC"]["n"] == 2 and t["N1"]["agent"]["correct"]["k"] == 1
    allp, alla = t["all"]["pipeline"], t["all"]["agent"]
    assert (allp["correct"]["k"], allp["flagged"]["k"], alla["correct"]["k"], alla["silent"]["k"]) == (2, 1, 2, 1)
    assert allp["correct"]["ci"] == list(exact_interval(2, 3))
    c = t["all"]["cost"]
    assert c["pipeline"]["tokens_per_q"] == 220 and c["agent"]["tokens_per_q"] == 1050
    assert c["agent"]["usd_per_q"] == pytest.approx((1000 * 0.10 + 50 * 0.50) / 1e6)
    assert res["prices"]["read_on"] == "2026-10-18" and "descriptive" in res["status"]


# ------------------------------------------------------------------ the paired difference

def qs_from(pairs):
    """pairs: (pipeline group, agent group) per question."""
    return {f"Q{i}": {"pipeline": {"group": p, "ambiguity": None}, "agent": {"group": a, "ambiguity": None}}
            for i, (p, a) in enumerate(pairs)}


def test_below_20_discordant_questions_the_paired_result_is_exact():
    qs = qs_from([("correct", "silent")] * 3 + [("silent", "correct")] + [("correct", "correct")] * 6)
    p = ac.paired(qs, sorted(qs), "correct")
    assert (p["b"], p["c"], p["discordant"], p["difference_points"]) == (3, 1, 4, 20.0)
    assert p["sign_test_p"] == sign_test(3, 1) and p["share_b_ci"] == list(exact_interval(3, 4))
    s = ac.paired(qs, sorted(qs), "silent")
    assert (s["b"], s["c"]) == (1, 3) and "exact" in s["method"]


def test_at_20_or_more_discordant_questions_the_bootstrap_is_seeded_and_fixed():
    qs = qs_from([("correct", "silent")] * 15 + [("silent", "correct")] * 5 + [("correct", "correct")] * 30)
    p = ac.paired(qs, sorted(qs), "correct")
    assert p["discordant"] == 20 and "10000 resamples" in p["method"] and str(ac.SEED) in p["method"]
    lo, hi = p["difference_ci_points"]
    assert lo < p["difference_points"] == 20.0 < hi
    assert ac.paired(qs, sorted(qs), "correct")["difference_ci_points"] == [lo, hi]          # reproducible
    one_way = qs_from([("correct", "silent")] * 25)
    assert ac.paired(one_way, sorted(one_way), "correct")["difference_ci_points"] == [100.0, 100.0]


def test_the_cli_prints_the_report_and_writes_the_json(tmp_path, capsys):
    recs, prows, arows = base(tmp_path)
    assert run(tmp_path, recs, prows, arows) == 0
    out = capsys.readouterr().out
    assert "descriptive" in out and "Paired difference" in out and "classify and the agent's own scorer" in out
    data = json.loads((tmp_path / "out.json").read_text())
    assert data["agent_protocol_unrecorded"] == [] and data["paired"][0]["what"] == "correct"


# ------------------------------------------------------------------ agent case sheets

def test_agent_sheets_show_every_query_whole_and_nothing_that_names_the_system(tmp_path):
    r = rec("Q1", gold=(1, 2))
    code = "a = sql('select id from users')\nb = cypher('match (u) return u.id')\nprint(sorted(set(a) & set(b)))"
    tr = [{"tool": "sql", "input": "{...}", "input_full": {"query": "SELECT id FROM users WHERE reputation < 50"},
           "result": "ERROR: secret error text", "error": True},
          {"tool": "_text", "text": "Let me think as Claude would"},
          {"tool": "python", "input": "{...}", "input_full": {"code": code}, "result": "[1, 2, 3]"},
          {"tool": "es", "input": "{...}", "input_full": {"body": {"query": {"match": {"body": "word"}}}}}]
    a = arow("Q1", r, ans(1, 2, 3), transcript=tr)
    p = prow("Q2", "correct")
    files = [write(tmp_path, "agent_run.json", {"model": "claude-haiku-5-5"}, [a]),
             write(tmp_path, "pipe_off.json", {}, [p])]
    sheets, key = cs.build(files, {"Q1": r, "Q2": rec("Q2")}, "classify", 0, 1)
    assert len(sheets) == 1 and key["S001"]["system"] == "agent" and key["S001"]["outcome"] == "wrong"
    s = sheets[0]
    assert "SELECT id FROM users WHERE reputation < 50" in s and "print(sorted(set(a) & set(b)))" in s
    assert "\n  b = cypher(" in s and '{"query": {"match": {"body": "word"}}}' in s
    assert "Plan of the answer key" in s and "Correct answer: 1, 2 (2 items)" in s
    for hidden in ("secret error text", "Let me think", "claude", "haiku", "agent_run", "[1, 2, 3]"):
        assert hidden.lower() not in s.lower()


def test_an_agent_case_is_silent_by_classify_and_an_older_cut_query_is_marked(tmp_path):
    r = rec("Q1", gold=(1, 2))
    repeat = arow("Q1", r, ans(1, 2, 2))                           # wrong for the agent scorer, correct by classify
    assert cs.build([write(tmp_path, "a.json", {}, [repeat])], {"Q1": r}, "classify", 0, 1)[0] == []
    old = {"question_id": "Q1", "template": "H3", "arm": "python", "outcome": "wrong", "got": [1],
           "transcript": [{"tool": "sql", "input": '{"query": "SELECT a, b, c FROM t WHERE x ...'}]}
    sheets, _ = cs.build([write(tmp_path, "b.json", {}, [old])], {"Q1": r}, "classify", 0, 1)
    assert "only the first 600 characters are recorded" in sheets[0]


def test_the_agent_transcript_keeps_each_query_whole():
    from tests.benchmark_v2.test_agent_baseline import C, Scripted, Stores, T, final_set, ids
    long_q = "SELECT id FROM users WHERE " + " OR ".join(f"id = {i}" for i in range(200))
    res = ab.run_agent("q?", Scripted([T(C("sql", query=long_q)), T(final_set(1))]), Stores(sql=ids(1)), "s",
                       ab.tool_definitions("plain", 10_000), arm="plain")
    call = res.transcript[0]
    assert call["input_full"] == {"query": long_q} and len(call["input"]) < len(long_q)


def test_the_bootstrap_limits_are_the_nearest_rank_percentiles_of_the_seeded_resamples():
    import math
    import random
    vals = list(range(1, 101))
    assert (ac._nearest_rank(vals, 0.025), ac._nearest_rank(vals, 0.975)) == (3, 98)
    qs = qs_from([("correct", "silent")] * 12 + [("silent", "correct")] * 9 + [("correct", "correct")] * 19)
    ids = sorted(qs)
    d = [1 if qs[q]["pipeline"]["group"] == "correct" and qs[q]["agent"]["group"] != "correct" else
         -1 if qs[q]["agent"]["group"] == "correct" and qs[q]["pipeline"]["group"] != "correct" else 0 for q in ids]
    rng = random.Random(ac.SEED)                     # the registered seed, written out independently
    means = sorted(100.0 * sum(d[rng.randrange(len(d))] for _ in range(len(d))) / len(d) for _ in range(10_000))
    want = [means[math.ceil(0.025 * 10_000) - 1], means[math.ceil(0.975 * 10_000) - 1]]
    assert ac.paired(qs, ids, "correct")["difference_ci_points"] == want


def test_the_paired_silent_difference_uses_silent_after_the_ambiguity_rule():
    qs = qs_from([("silent", "silent")])
    qs["Q0"]["pipeline"]["ambiguity"] = "exclusive"             # the pipeline's answer is the other reading
    p = ac.paired(qs, ["Q0"], "silent")
    assert (p["pipeline"], p["agent"], p["b"], p["c"]) == (0, 1, 0, 1)


def test_the_bootstrap_draws_from_the_case_sheet_seed(monkeypatch):
    import random
    from benchmark_v2.case_sheets import SEED as SHEET_SEED
    seeds = []

    class Recording(random.Random):
        def __init__(self, *a):
            seeds.append(a)
            super().__init__(*a)
    monkeypatch.setattr(ac.random, "Random", Recording)
    qs = qs_from([("correct", "silent")] * 20)
    ac.paired(qs, sorted(qs), "correct")
    assert seeds == [(SHEET_SEED,)] and ac.SEED == SHEET_SEED


def test_out_never_overwrites_an_existing_file(tmp_path, capsys):
    """Batch 115b: --out naming an existing file (on 2026-11-29, a raw agent result file) is refused and the file
    is left as it was."""
    recs, prows, arows = base(tmp_path)
    raw = tmp_path / "out.json"
    raw.write_text('{"meta": {"arm": "python"}, "rows": ["kept"]}')
    assert run(tmp_path, recs, prows, arows) == ac.EXIT_INPUT
    assert "already exists" in capsys.readouterr().err
    assert raw.read_text() == '{"meta": {"arm": "python"}, "rows": ["kept"]}'
