"""Batch 124 (build item 12): P2 replays (``p2_replay``) and scoring (``p2_score``), on toy files.

The plan tests use question records generated on the synthetic oracle (D01 at T = 10, H = 40) and hand-made OFF rows;
the run tests use a fake runner in place of ``run_slice``; the scorer tests use hand-made samples and replay outputs.
"""
import json
from pathlib import Path

import pytest

from benchmark_v2 import catalogue_d, p2_replay, p2_score, questions
from tests.benchmark_v2.test_questions import world  # noqa: F401  (fixture)

T, H = 10, 40


# ============================================================================ helpers

def _write(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return path


def _meta(**over):
    m = {"translator_model": "ollama:gpt-oss:20b", "planner_model": "ollama:gpt-oss:20b", "questions_file": "q.jsonl",
         "cap": 10000, "bind_policy": "cost", "semantic_checks": False, "reply_bonus": "0", "complete": True,
         "ollama_sampling": "zero", "ollama_think": None, "providers": None}
    m.update(over)
    return m


@pytest.fixture()
def qfile(world, tmp_path):
    _, db, _ = world
    recs, _ = questions.build_records([t for t in catalogue_d.TEMPLATES if t.id == "D01"], db, seed=11,
                                      per_template=4, t_independent=T, h_cap=H)
    p = tmp_path / "questions_toy.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return p, recs


def _row(rec, outcome, queries=None, raw=None, precision=1.0, recall=1.0, records=None, calls=2, total_s=10.0):
    plan = {"steps": rec["plan"]}
    return {"question_id": rec["question_id"], "template": rec["template"], "split": rec["split"],
            "text": rec["text"], "outcome": outcome, "plan": plan, "executed_plan": plan, "plan_equal": True,
            "queries": queries if queries is not None else {"a": "MATCH (u:User) RETURN u.id AS id",
                                                             "b": "SELECT id FROM users WHERE reputation >= 5"},
            "translation_raw": raw or {}, "precision": precision, "recall": recall,
            "step_records": records or [{"step": "a", "status": "complete", "value_size": 3},
                                        {"step": "b", "status": "complete", "value_size": 3}],
            "usage": {"translator": {"calls": calls}, "planner": {"calls": 1}},
            "total_s": total_s, "phase_ms": {"plan": 4000.0}, "guarantee": "exact",
            "answer_digest": {"type": "ids", "size": 2}}


@pytest.fixture()
def off_file(qfile, tmp_path):
    """An OFF file: one silent row, one correct row with a vacuous draft, two plain correct rows."""
    qp, recs = qfile
    rows = [_row(recs[0], "wrong", precision=0.5, recall=1.0),
            _row(recs[1], "correct", raw={"b": ["SELECT id FROM users WHERE reputation >= 5 OR TRUE",
                                                "SELECT id FROM users WHERE reputation >= 5"]}),
            _row(recs[2], "correct"), _row(recs[3], "correct")]
    return _write(tmp_path / "t0_toy_cost_1.json", {"meta": _meta(questions_file=str(qp)), "rows": rows}), recs


# ============================================================================ plan: setup and K

def test_k_is_1_at_temperature_0_and_3_otherwise():
    assert p2_replay.setup_of("f", _meta())["K"] == 1
    assert p2_replay.setup_of("f", _meta(ollama_sampling="model"))["K"] == 3
    hosted = p2_replay.setup_of("f", _meta(translator_model="claude-haiku-5-5", planner_model="claude-haiku-5-5",
                                           ollama_sampling="model"))
    assert hosted["K"] == 3 and hosted["hosted"]


@pytest.mark.parametrize("over, why", [({"semantic_checks": True}, "checks on"), ({"reply_bonus": "4000"}, "bonus"),
                                       ({"complete": False}, "incomplete"), ({"translator_model": None}, "metadata")])
def test_setup_refuses_files_that_are_not_registered_off_runs(over, why):
    with pytest.raises(p2_replay.Refused):
        p2_replay.setup_of("f", _meta(**over))


def test_replay_env_sets_the_controlled_variables_and_keeps_the_rest():
    base = {"HETERORAG_SEMANTIC_CHECKS": "1", "HETERORAG_REPLY_BONUS": "4000", "ANTHROPIC_API_KEY": "k", "PATH": "/x"}
    st = p2_replay.setup_of("f", _meta(ollama_think="false"))
    off, on = p2_replay.replay_env(st, "off", base), p2_replay.replay_env(st, "on", base)
    assert "HETERORAG_SEMANTIC_CHECKS" not in off and on["HETERORAG_SEMANTIC_CHECKS"] == "1"
    assert "HETERORAG_REPLY_BONUS" not in off and off["HETERORAG_OLLAMA_SAMPLING"] == "zero"
    assert off["HETERORAG_OLLAMA_THINK"] == "false" and off["HETERORAG_TRANSLATOR_MODEL"] == "ollama:gpt-oss:20b"
    assert off["ANTHROPIC_API_KEY"] == "k" and off["PATH"] == "/x"
    dflt = p2_replay.replay_env(p2_replay.setup_of("f", _meta(ollama_sampling="model")), "off", base)
    assert "HETERORAG_OLLAMA_SAMPLING" not in dflt


# ============================================================================ plan: the samples

def test_samples_a_and_b2_with_the_draft_rule(off_file, tmp_path):
    path, recs = off_file
    s = p2_replay.build_plan([str(path)], [], True, tmp_path / "p2")
    by = {c["question_id"]: c for c in s["cases"]}
    assert by[recs[0]["question_id"]]["sample"] == "A"
    b2 = by[recs[1]["question_id"]]
    assert b2["sample"] == "B2" and b2["key"] == ["D01", "b", "R3"]
    assert {"step": "b", "check": "R3", "where": "draft 1"} in b2["firings"]
    assert recs[2]["question_id"] not in by and recs[3]["question_id"] not in by        # skipped: nothing fires
    reps = s["replays"]
    assert [(r["arm"], r["k"]) for r in reps] == [("off", 1), ("on", 1)]
    assert reps[0]["out"].endswith("t0_toy_cost_1.off.k1.json")


def test_b2_key_takes_the_first_step_then_the_fixed_check_order(qfile):
    _, recs = qfile
    row = _row(recs[0], "correct")
    fs = [{"step": "b", "check": "C0", "where": "final"}, {"step": "a", "check": "R7", "where": "final"},
          {"step": "a", "check": "R3", "where": "draft 1"}, {"step": "-", "check": "C6", "where": "c6 replay"}]
    assert p2_replay.b2_key(row, fs) == ("D01", "a", "R3")
    assert p2_replay.b2_key(row, [{"step": "-", "check": "C6", "where": "c6 replay"}]) == ("D01", "-", "C6")


def test_c6_firing_puts_a_correct_row_in_b2(off_file, tmp_path):
    path, recs = off_file
    rep = _write(tmp_path / "c6.json", {"files": {str(path): {"row_status": {recs[2]["question_id"]: "fired"}}}})
    s = p2_replay.build_plan([str(path)], [str(rep)], False, tmp_path / "p2")
    c = next(c for c in s["cases"] if c["question_id"] == recs[2]["question_id"])
    assert c["sample"] == "B2" and c["key"] == ["D01", "-", "C6"]


def test_plan_refuses_without_a_c6_report_unless_marked(off_file, tmp_path):
    path, _ = off_file
    with pytest.raises(p2_replay.Refused, match="C6"):
        p2_replay.build_plan([str(path)], [], False, tmp_path / "p2")
    assert p2_replay.build_plan([str(path)], [], True, tmp_path / "p2")["c6_missing"] is True


def test_plan_prints_calls_and_hours_from_the_recorded_means(off_file, tmp_path):
    path, _ = off_file
    s = p2_replay.build_plan([str(path)], [], True, tmp_path / "p2")
    f = s["files"]["t0_toy_cost_1.json"]
    assert f["replays_of_cases"] == 4                                    # 2 cases x K 1 x 2 arms
    assert f["expected_translator_calls"] == 8                            # 4 replays x 2 calls
    assert f["expected_hours"] == round(4 * 6.0 / 3600, 2)                # 10 s less 4 s of planning
    text = p2_replay.render_plan(s)
    assert "calls" in text and "hours" in text and "--no-c6" in text


def test_max_cases_keeps_n_of_each_sample_and_marks_the_samples_limited(off_file, tmp_path):
    path, _ = off_file
    s = p2_replay.build_plan([str(path)], [], True, tmp_path / "p2", max_cases=1)
    assert s["limited"] and [c["sample"] for c in s["cases"]] == ["A", "B2"]


def test_repaired_rows_without_drafts_are_counted(qfile, tmp_path):
    qp, recs = qfile
    row = dict(_row(recs[0], "correct"), translation_repairs=1, translation_raw={})
    path = _write(tmp_path / "t0_nodraft_cost_1.json", {"meta": _meta(questions_file=str(qp)), "rows": [row]})
    s = p2_replay.build_plan([str(path)], [], True, tmp_path / "p2nd")
    assert s["files"]["t0_nodraft_cost_1.json"]["repaired_rows_without_drafts"] == 1
    assert "no recorded drafts" in p2_replay.render_plan(s)


def test_a_c6_report_without_row_status_is_refused(off_file, tmp_path):
    path, _ = off_file
    rep = _write(tmp_path / "c6_old.json", {"files": {str(path): {"fired": 0}}})
    with pytest.raises(p2_replay.Refused, match="per-row status"):
        p2_replay.build_plan([str(path)], [str(rep)], False, tmp_path / "p2")


def test_plan_command_never_overwrites_and_refuses_dev_like_dirs(off_file, tmp_path):
    path, _ = off_file
    d = tmp_path / "p2_smoke"
    assert p2_replay.main(["plan", str(path), "--no-c6", "--out-dir", str(d)]) == 0
    before = (d / "samples.json").read_text()
    assert p2_replay.main(["plan", str(path), "--no-c6", "--out-dir", str(d)]) == 2
    assert (d / "samples.json").read_text() == before
    assert p2_replay.main(["plan", str(path), "--no-c6", "--out-dir", str(tmp_path / "questions_v2_dev_x")]) == 2


def test_plan_refuses_a_test_split_question_file(off_file, tmp_path):
    path, recs = off_file
    qp = Path(json.loads(path.read_text())["meta"]["questions_file"])
    qp.write_text(qp.read_text() + json.dumps(dict(recs[0], question_id="X-1", split="test")) + "\n")
    with pytest.raises(p2_replay.Refused, match="test"):
        p2_replay.build_plan([str(path)], [], True, tmp_path / "p2")


# ============================================================================ run

class FakeRunner:
    """Writes a run_slice-like output for the ids asked; ``infra`` maps an output name to ids that fail there."""

    def __init__(self, infra=None, rc=0):
        self.calls, self.infra, self.rc = [], infra or {}, rc

    def __call__(self, argv, env):
        self.calls.append((argv, env))
        out = Path(argv[argv.index("--out") + 1])
        ids = argv[argv.index("--ids") + 1].split(",")
        bad = self.infra.get(out.name, set())
        rows = [{"question_id": q, "outcome": "abstain_unexpected", "infra": True} if q in bad
                else {"question_id": q, "outcome": "correct"} for q in ids]
        out.write_text(json.dumps({"meta": {"complete": True}, "rows": rows}))
        return self.rc


@pytest.fixture()
def samples(off_file, tmp_path):
    path, _ = off_file
    return p2_replay.build_plan([str(path)], [], True, tmp_path / "p2")


def test_run_starts_missing_outputs_and_sets_the_arm(samples):
    fr = FakeRunner()
    assert p2_replay.run(samples, runner=fr, say=lambda m: None) == 0
    assert len(fr.calls) == 2
    (a0, e0), (a1, e1) = fr.calls
    assert "--resume" not in a0 and "--plan-from" in a0 and "HETERORAG_SEMANTIC_CHECKS" not in e0
    assert e1["HETERORAG_SEMANTIC_CHECKS"] == "1"


def test_run_skips_complete_and_resumes_incomplete_outputs(samples):
    off_out, on_out = (Path(r["out"]) for r in samples["replays"])
    off_out.parent.mkdir(parents=True, exist_ok=True)
    off_out.write_text(json.dumps({"meta": {"complete": True}, "rows": []}))
    on_out.write_text(json.dumps({"meta": {"complete": False}, "rows": []}))
    fr = FakeRunner()
    assert p2_replay.run(samples, runner=fr, say=lambda m: None) == 0
    assert len(fr.calls) == 1 and "--resume" in fr.calls[0][0]
    assert json.loads(off_out.read_text())["rows"] == []                  # the complete output was not touched


def test_run_reruns_infrastructure_failures_and_logs_them(samples):
    qid = samples["replays"][0]["ids"][0]
    fr = FakeRunner(infra={"t0_toy_cost_1.off.k1.json": {qid}})
    assert p2_replay.run(samples, runner=fr, say=lambda m: None) == 0
    log = json.loads((Path(samples["replays"][0]["out"]).parent / "reruns.json").read_text())
    assert log == [{"replay": samples["replays"][0]["out"], "rerun": 1, "ids": [qid],
                    "out": samples["replays"][0]["out"].replace(".json", ".rerun1.json")}]


def test_run_stops_after_max_reruns(samples):
    qid = samples["replays"][0]["ids"][0]
    stem = "t0_toy_cost_1.off.k1"
    fr = FakeRunner(infra={f"{stem}.json": {qid}, f"{stem}.rerun1.json": {qid}, f"{stem}.rerun2.json": {qid},
                           f"{stem}.rerun3.json": {qid}})
    assert p2_replay.run(samples, runner=fr, say=lambda m: None) == 0
    outs = [Path(a[a.index("--out") + 1]).name for a, _ in fr.calls]
    assert f"{stem}.rerun2.json" in outs and f"{stem}.rerun3.json" not in outs


def test_run_filters_by_file_or_rung_and_stops_on_a_failure(samples):
    assert p2_replay.run(samples, only_file="nope.json", runner=FakeRunner(), say=lambda m: None) == 2
    fr = FakeRunner(rc=75)
    assert p2_replay.run(samples, only_rung="ollama:gpt-oss:20b@zero", runner=fr, say=lambda m: None) == 75
    assert len(fr.calls) == 1


def test_run_command_refuses_a_changed_off_file(off_file, tmp_path):
    path, _ = off_file
    d = tmp_path / "p2run"
    assert p2_replay.main(["plan", str(path), "--no-c6", "--out-dir", str(d)]) == 0
    path.write_text(path.read_text() + " ")
    assert p2_replay.main(["run", "--samples", str(d / "samples.json")]) == 2


def test_infra_markers_cover_api_store_and_crash_failures():
    assert p2_replay.is_infra({"infra": True})
    assert p2_replay.is_infra({"reason": "crash: KeyError: x"})
    assert p2_replay.is_infra({"step_errors": ["neo4j ServiceUnavailable: no route"]})
    assert not p2_replay.is_infra({"outcome": "wrong", "step_errors": ["syntax error at or near FROM"]})


# ============================================================================ scorer

def _samples(tmp_path, cases, k=1, n_correct=100):
    files = {"f.json": {"setup": {"K": k, "rung": "r", "providers": None}, "n_correct": n_correct}}
    replays = []
    for arm in ("off", "on"):
        for i in range(1, k + 1):
            replays.append({"off_file": "f.json", "arm": arm, "k": i, "ids": [c["question_id"] for c in cases],
                            "out": str(tmp_path / f"f.{arm}.k{i}.json")})
    return {"files": files, "cases": cases, "replays": replays}


def _outputs(tmp_path, table, meta=None):
    """table: (arm, k) -> {qid: outcome or row}."""
    for (arm, k), d in table.items():
        rows = [v if isinstance(v, dict) else {"question_id": q, "outcome": v, "usage": {"translator": {"calls": 2 if arm == "off" else 3}}}
                for q, v in d.items()]
        for r, q in zip(rows, d):
            r.setdefault("question_id", q)
        _write(tmp_path / f"f.{arm}.k{k}.json", {"meta": dict({"complete": True, "providers": None}, **(meta or {}).get(arm, {})), "rows": rows})


def _a(q, key=("D01", "final", "superset")):
    return {"off_file": "f.json", "question_id": q, "sample": "A", "template": key[0], "key": list(key)}


def _b(q, key=("D01", "b", "R3")):
    return {"off_file": "f.json", "question_id": q, "sample": "B2", "template": key[0], "key": list(key), "firings": []}


def test_groups_and_majority():
    assert p2_score.group({"outcome": "partial_valid"}) == "abstained or flagged"
    assert p2_score.group({"outcome": "abstain_unexpected"}) == "abstained or flagged"
    assert p2_score.group({"outcome": "partial_violated"}) == "silent"
    assert p2_score.group({"outcome": "weird"}) == "other"
    assert p2_score.majority(["correct", "silent", "correct"]) == "correct"
    assert p2_score.majority(["correct", "silent", "other"]) == "unstable"
    assert p2_score.majority(["other", "other", "correct"]) == "other"


def test_sign_test_direction_is_turned_exceeds_harmed():
    assert p2_score.sign_test_one_sided(5, 0) == pytest.approx(1 / 32)
    assert p2_score.sign_test_one_sided(0, 5) == 1.0
    assert p2_score.sign_test_one_sided(3, 1) == pytest.approx(5 / 16)
    assert p2_score.sign_test_one_sided(1, 3) == pytest.approx(15 / 16)
    assert p2_score.sign_test_one_sided(0, 0) == 1.0


def test_turned_pattern_needs_more_than_half_of_its_cases(tmp_path):
    cases = [_a("q1"), _a("q2"), _a("q3", ("D01", "step1", "empty"))]
    _outputs(tmp_path, {("off", 1): {"q1": "wrong", "q2": "wrong", "q3": "wrong"},
                        ("on", 1): {"q1": "correct", "q2": "wrong", "q3": "correct"}})
    s = p2_score.score(_samples(tmp_path, cases))
    assert s["b"] == 1 and s["turned_patterns"] == [["D01", "step1", "empty"]]
    assert s["became_correct"][:2] == [2, 3]


def test_unstable_arms_with_k3(tmp_path):
    cases = [_a("a1"), _b("b1"), _b("b2", ("D01", "a", "C0"))]
    _outputs(tmp_path, {("off", 1): {"a1": "wrong", "b1": "correct", "b2": "correct"},
                        ("off", 2): {"a1": "wrong", "b1": "correct", "b2": "wrong"},
                        ("off", 3): {"a1": "wrong", "b1": "correct", "b2": "abstain_unexpected"},
                        ("on", 1): {"a1": "correct", "b1": "correct", "b2": "wrong"},
                        ("on", 2): {"a1": "wrong", "b1": "wrong", "b2": "wrong"},
                        ("on", 3): {"a1": "abstain_unexpected", "b1": "abstain_unexpected", "b2": "wrong"}})
    s = p2_score.score(_samples(tmp_path, cases, k=3))
    by = {c["question_id"]: c for c in s["cases"]}
    assert by["a1"]["on"] == "unstable" and not by["a1"]["turned"]       # unstable arm: not turned
    assert by["b1"]["on"] == "unstable" and by["b1"]["harmed"]           # unstable ON counts as not correct
    assert by["b2"]["off"] == "unstable" and not by["b2"]["harmed"]      # unstable OFF: neither
    assert s["unstable"] == {"r off": 1, "r on": 2}


def test_persisting_infrastructure_failure_is_other_and_a_rerun_success_counts(tmp_path):
    cases = [_b("b1"), _b("b2", ("D01", "a", "R1"))]
    _outputs(tmp_path, {("off", 1): {"b1": "correct", "b2": "correct"},
                        ("on", 1): {"b1": {"outcome": "abstain_unexpected", "infra": True},
                                    "b2": {"outcome": "abstain_unexpected", "infra": True}}})
    _write(tmp_path / "f.on.k1.rerun1.json", {"meta": {"complete": True}, "rows": [
        {"question_id": "b1", "outcome": "correct"}, {"question_id": "b2", "outcome": "abstain_unexpected", "infra": True}]})
    _write(tmp_path / "f.on.k1.rerun2.json", {"meta": {"complete": True}, "rows": [
        {"question_id": "b2", "outcome": "abstain_unexpected", "infra": True}]})
    s = p2_score.score(_samples(tmp_path, cases))
    by = {c["question_id"]: c for c in s["cases"]}
    assert by["b1"]["on"] == "correct" and not by["b1"]["harmed"]
    assert by["b2"]["on"] == "other" and by["b2"]["harmed"] and by["b2"]["persisting_infra"]
    assert s["other_arm_cases"] == [["f.json", "b2", "B2", "correct", "other", True]]
    assert s["b_c_without_other_arms"] == [0, 0] and s["c"] == 1
    assert len(s["reruns"]) == 2


def test_t_a_needs_p_below_005_and_a_first_contact_pattern(tmp_path):
    keys = [("D01", f"s{i}", "empty") for i in range(5)]
    cases = [_a(f"q{i}", k) for i, k in enumerate(keys)]
    table = {("off", 1): {f"q{i}": "wrong" for i in range(5)}, ("on", 1): {f"q{i}": "correct" for i in range(5)}}
    _outputs(tmp_path, table)
    s = p2_score.score(_samples(tmp_path, cases))
    assert s["b"] == 5 and s["p_one_sided"] == pytest.approx(1 / 32) and not s["T_a"]
    cases[0] = _a("q0", ("H1", "s0", "empty"))
    assert p2_score.score(_samples(tmp_path, cases))["T_a"]


def test_exclusions_and_failed_c6_control(tmp_path):
    cases = [_a("q1"), _a("q2", ("D01", "s2", "empty")), _b("b1")]
    _outputs(tmp_path, {("off", 1): {"q1": "wrong", "q2": "wrong", "b1": "correct"},
                        ("on", 1): {"q1": "correct", "q2": "correct", "b1": "correct"}})
    s = p2_score.score(_samples(tmp_path, cases), {"q1"}, {("f.json", "q2")})
    assert s["n_A"] == 0 and len(s["excluded"]) == 2
    _outputs(tmp_path, {("off", 1): {"q1": "wrong", "q2": "wrong", "b1": "correct"},
                        ("on", 1): {"q1": "correct", "q2": "correct", "b1": "correct"}},
             meta={"on": {"counts_for_F": False}})
    s = p2_score.score(_samples(tmp_path, cases))
    assert s["n_A"] == 0 and s["n_B2"] == 0 and len(s["not_for_F"]) == 3


def test_coverage_cost_noise_and_p3(tmp_path):
    cases = [_b("b1"), _b("b2", ("D01", "a", "R1")), _a("q1")]
    _outputs(tmp_path, {("off", 1): {"b1": "correct", "b2": "wrong", "q1": "wrong"},
                        ("on", 1): {"b1": "wrong", "b2": "correct", "q1": "wrong"}})
    s = p2_score.score(_samples(tmp_path, cases, n_correct=50))
    assert s["coverage_cost"][:3] == [1, 50, 0.02]
    assert s["b2_not_correct_in_off_replay"] == [1, 2]
    assert s["P3"][:2] == [9, 6] and s["P3"][2] == pytest.approx(1.5) and s["P3_target_met"]
    assert s["abstainer_b"] == 0


def test_score_command_never_overwrites(tmp_path):
    cases = [_a("q1")]
    _outputs(tmp_path, {("off", 1): {"q1": "wrong"}, ("on", 1): {"q1": "correct"}})
    sp = _write(tmp_path / "samples.json", _samples(tmp_path, cases))
    out = tmp_path / "score.json"
    assert p2_score.main(["--samples", str(sp), "--out", str(out)]) == 0
    assert p2_score.main(["--samples", str(sp), "--out", str(out)]) == 2


def test_limited_samples_carry_a_banner(tmp_path):
    cases = [_a("q1")]
    _outputs(tmp_path, {("off", 1): {"q1": "wrong"}, ("on", 1): {"q1": "correct"}})
    smp = dict(_samples(tmp_path, cases), limited=True, max_cases=2)
    s = p2_score.score(smp)
    assert s["banner"] == ["limited to 2 case(s) of each sample per file"]
    assert "NOT the registered samples" in p2_score.render(s)


def test_c5_counter_puts_a_correct_row_in_b2(qfile, tmp_path):
    qp, recs = qfile
    steps = [{"id": "a", "op": "retrieve", "output": "user", "kind": "set", "store": "graph", "question": "x"},
             {"id": "b", "op": "retrieve", "output": "user", "kind": "set", "store": "sql", "question": "y",
              "inputs": ["a"], "bind": {"input": "a", "entity": "user", "param": "a"}}]
    row = _row(recs[0], "correct", queries={"a": "MATCH (u:User) RETURN u.id AS id",
                                            "b": "SELECT id FROM users WHERE id = ANY(%(a)s)"},
               records=[{"step": "a", "status": "complete", "value_size": 3},
                        {"step": "b", "status": "complete", "value_size": 3, "outside_bound": 2}])
    row["plan"] = row["executed_plan"] = {"steps": steps}
    path = _write(tmp_path / "t0_c5_cost_1.json", {"meta": _meta(questions_file=str(qp)), "rows": [row]})
    s = p2_replay.build_plan([str(path)], [], True, tmp_path / "p2c5")
    (c,) = s["cases"]
    assert c["sample"] == "B2" and c["key"] == ["D01", "b", "C5"]


def test_an_a_case_with_an_unstable_off_arm_is_not_turned(tmp_path):
    cases = [_a("a2")]
    _outputs(tmp_path, {("off", 1): {"a2": "wrong"}, ("off", 2): {"a2": "correct"}, ("off", 3): {"a2": "abstain_unexpected"},
                        ("on", 1): {"a2": "correct"}, ("on", 2): {"a2": "correct"}, ("on", 3): {"a2": "correct"}})
    (c,) = p2_score.score(_samples(tmp_path, cases, k=3))["cases"]
    assert c["off"] == "unstable" and c["on"] == "correct" and not c["turned"]



def test_provider_settings_compared_only_when_the_off_file_records_them(tmp_path):
    cases = [_a("q1")]
    _outputs(tmp_path, {("off", 1): {"q1": "wrong"}, ("on", 1): {"q1": "correct"}},
             meta={"off": {"providers": {"translator": {"timeout": 600}}}, "on": {"providers": {"translator": {"timeout": 600}}}})
    s = p2_score.score(_samples(tmp_path, cases))                          # the OFF file records none
    assert s["provider_differences"] == [] and s["providers_not_recorded"] == ["f.json"]
    assert "record no provider settings" in p2_score.render(s)
    smp = _samples(tmp_path, cases)
    smp["files"]["f.json"]["setup"]["providers"] = {"translator": {"timeout": 600}}
    _outputs(tmp_path, {("off", 1): {"q1": "wrong"}, ("on", 1): {"q1": "correct"}},
             meta={"off": {"providers": {"translator": {"timeout": 600}}}, "on": {"providers": {"translator": {"timeout": 1800}}}})
    s = p2_score.score(smp)
    assert s["provider_differences"] == [str(tmp_path / "f.on.k1.json")] and s["providers_not_recorded"] == []
