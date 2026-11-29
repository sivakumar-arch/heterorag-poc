"""Batch 111: dev_pass scores what P1 registers (F, the registered S, the design-clean subset, C0, C6, FA_ne, FA_e,
the q grid, strata, question-level pooling, patterns, n against L, T-c, the discordant patterns)."""
import json

import pytest

from benchmark_v2 import dev_pass as dp
from heterorag.federation.semantic_checks import Signatures

SIGS = Signatures.poc()
C0_QUERY = "SELECT DISTINCT name AS id FROM badges"          # a badge name renamed to id: C0
CLEAN = "SELECT id FROM users WHERE reputation > 5"


def _row(qid, template, outcome, c0=False, empty=False, sig="a", checks=False):
    plan = {"steps": [{"id": "s1", "op": "retrieve", "store": "sql", "output": "user", "kind": "set",
                       "question": sig}]}
    size = 0 if empty else 3
    return {"question_id": qid, "template": template, "outcome": outcome, "plan_equal": False,
            "executed_plan": plan, "plan": plan, "queries": {"s1": C0_QUERY if c0 else CLEAN},
            "answer_digest": {"type": "ids", "size": size, "sha1": f"h{qid}{size}"}, "guarantee": "exact",
            "step_records": [{"step": "s1", "status": "complete", "value_size": size, "value_hash": "x",
                              "outside_bound": None}], "semantic_checks": checks, "text": "users"}


def _rec(qid, template, n1=False):
    r = {"question_id": qid, "template": template, "answer_type": "ids", "gold": [] if n1 else [1, 2, 3],
         "variant": 0}
    if n1:
        r["control"] = "N1"
    return r


# ---------------------------------------------------------------- one row

def test_c0_is_replayed_on_sql_only_and_enters_s_f_and_design_clean():
    res, why = dp.fired(_row("Q", "D05", "wrong", c0=True), SIGS, c6="passed", c6_given=True)
    assert res["C0"] is True and why["C0"] == ["s1"]
    assert res["S"] is True and res["R1-R5"] is False and res["F"] is True and res["design-clean"] is True
    res, _ = dp.fired(_row("Q", "D05", "wrong"), SIGS, c6="passed", c6_given=True)
    assert res["C0"] is False and res["S"] is False and res["F"] is False
    g = _row("Q", "D05", "wrong", c0=True)
    g["executed_plan"]["steps"][0]["store"] = "graph"
    assert dp.fired(g, SIGS)[0]["C0"] is False                     # the validator applies C0 to SQL only
    assert dp.LABEL["C0"] == "C0 (SQL only)"


def test_c6_status_and_f_without_a_report():
    row = _row("Q", "D05", "wrong")
    assert dp.fired(row, SIGS)[0]["C6"] is None and dp.fired(row, SIGS)[0]["F"] is None
    for status, c6, f in (("fired", True, True), ("passed", False, False), ("no_scope", False, False),
                          ("skipped", None, None), ("unscored", None, None)):
        res, _ = dp.fired(row, SIGS, c6=status, c6_given=True)
        assert (res["C6"], res["F"]) == (c6, f), status


def test_three_valued_union():
    assert dp.or3(False, None, True) is True
    assert dp.or3(False, None) is None
    assert dp.or3(False, False) is False


# ---------------------------------------------------------------- classes and strata

def test_strata_and_classes():
    assert dp.strata_of(_rec("a", "H3")) == ["FC-O", "FC", "all"]
    assert dp.strata_of(_rec("a", "S2")) == ["FC-A", "FC", "all"]
    assert dp.strata_of(_rec("a", "D05E", n1=True)) == ["N1", "all"]
    assert dp.strata_of(_rec("a", "D01")) == ["REPEAT", "all"]
    assert dp.strata_of(None) == ["all"]
    assert dp.row_class(_row("a", "D05E", "correct", empty=True), _rec("a", "D05E", n1=True)) == "correct_e"
    assert dp.row_class(_row("a", "D05", "correct"), _rec("a", "D05")) == "correct_ne"
    rec = dict(_rec("a", "H2"), alt_golds={"exclusive": [1]}, alt_differs={"exclusive": True})
    from benchmark_v2.run_slice import answer_digest
    from heterorag.federation.answer import Answer
    row = dict(_row("a", "H2", "wrong"), answer_digest=answer_digest(Answer("ids", [1])))
    assert dp.row_class(row, rec) == "ambiguity"


# ---------------------------------------------------------------- statistics

def test_fa_q_interval_and_sign_test():
    assert dp.fa_q((2, 100), (5, 10), 0.05) == pytest.approx(0.95 * 0.02 + 0.05 * 0.5)
    assert dp.fa_q((2, 100), (0, 0), 0.0) == pytest.approx(0.02)
    assert dp.fa_q((2, 100), (0, 0), 0.05) is None and dp.fa_q((0, 0), (1, 2), 0.0) is None
    lo, hi = dp.exact_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 10), abs=1e-9)
    assert dp.exact_interval(10, 10)[1] == 1.0 and dp.exact_interval(0, 0) is None
    assert dp.sign_test(5, 0) == pytest.approx(0.0625) and dp.sign_test(0, 0) is None


# ---------------------------------------------------------------- pooling

def _score(rows, recs, c6=None, oracle=()):
    qs = {r["question_id"]: r for r in recs}
    return dp.score_file(rows, SIGS, qs, "narrow", c6, set(oracle))


def test_question_level_pooling_counts_a_question_once():
    recs = [_rec("A", "D05"), _rec("B", "D05")]
    f1 = _score([_row("A", "D05", "wrong", c0=True), _row("B", "D05", "correct", c0=True)], recs)
    f2 = _score([_row("A", "D05", "wrong"), _row("B", "D05", "correct", c0=True)], recs)
    pool = dp.pooled([f1, f2])
    q, r = pool["questions"]["REPEAT"]["S"], pool["rows"]["REPEAT"]["S"]
    assert (q["silent"], q["n_silent"], r["silent"], r["n_silent"]) == (1, 1, 1, 2)
    assert (q["ne"], q["n_ne"], r["ne"], r["n_ne"]) == (1, 1, 2, 2)


def test_pattern_detected_when_at_least_half_its_cases_fire():
    recs = [_rec(f"Q{i}", "D05") for i in range(6)]
    for flags, want in (((True,), True), ((False,), False), ((True, False), True), ((True, False, False), False),
                        ((True, True, False), True)):
        rows = [_row(f"Q{i}", "D05", "wrong", c0=c) for i, c in enumerate(flags)]
        pool = dp.pooled([_score(rows, recs)])
        [p] = pool["patterns"].values()
        assert p["cases"] == len(flags) and p["detected"]["S"] is want, flags


def _fc_world():
    """Six FIRST-CONTACT patterns (one per shape): F (by C0) detects H1, H2, H3; T (an empty exact answer)
    detects H4 and S1; S2 by neither. Correct rows: one REPEAT row, quiet; one N1 row answered with an empty set
    (T1 fires on it, F does not)."""
    shapes = {"H1": "c0", "H2": "c0", "H3": "c0", "H4": "empty", "S1": "empty", "S2": "none"}
    rows = [_row(f"{t}-1", t, "wrong", c0=k == "c0", empty=k == "empty") for t, k in shapes.items()]
    rows += [_row("D05-1", "D05", "correct"), _row("N1-1", "D05E", "correct", empty=True)]
    recs = [_rec(f"{t}-1", t) for t in shapes] + [_rec("D05-1", "D05"), _rec("N1-1", "D05E", n1=True)]
    return rows, recs


def test_registered_outputs_decidable_dominance_and_discordant_patterns():
    rows, recs = _fc_world()
    c6 = {r["question_id"]: "passed" for r in rows}
    reg = dp.registered_outputs(dp.pooled([_score(rows, recs, c6)]))
    assert reg["n"] == 6 and reg["decidable"] is True and reg["table"] is None
    tc = reg["T-c"]
    assert tc["detection (FC patterns)"] == {"F": 0.5, "T": pytest.approx(2 / 6)}
    assert tc["FA_q"]["F"] == pytest.approx(0.0) and tc["FA_q"]["T"] == pytest.approx(0.05)
    assert tc["verdict"] == "met"
    dc = reg["discordant"]
    assert (dc["F only"], dc["T only"], dc["both"], dc["neither"]) == (3, 2, 0, 1)
    assert dc["sign test p (two-sided, descriptive)"] == pytest.approx(1.0)


def test_not_decidable_gives_the_pattern_table_and_no_dominance():
    rows, recs = _fc_world()
    keep = {"H1-1", "H4-1", "D05-1", "N1-1"}
    rows = [r for r in rows if r["question_id"] in keep]
    reg = dp.registered_outputs(dp.pooled([_score(rows, recs, {r["question_id"]: "passed" for r in rows})]))
    assert reg["n"] == 2 and reg["decidable"] is False
    assert reg["T-c"]["verdict"] == "not evaluable (n below L)"
    assert {tuple(t["fires"][:1]) for t in reg["table"]} == {("F",), ("T",)}


def test_dominance_not_evaluable_without_c6_or_n1():
    rows, recs = _fc_world()
    assert dp.registered_outputs(dp.pooled([_score(rows, recs)]))["T-c"]["verdict"].startswith("not evaluable")
    rows = [r for r in rows if r["question_id"] != "N1-1"]
    reg = dp.registered_outputs(dp.pooled([_score(rows, recs, {r["question_id"]: "passed" for r in rows})]))
    assert reg["T-c"]["verdict"] == "not evaluable (FA_q at 5% or F not scored)"


def test_oracle_errors_and_ambiguity_leave_the_silent_count():
    rows, recs = _fc_world()
    sf = _score(rows, recs, oracle=["H1-1"])
    s = sf["stats"]["FC"]["S"]
    assert (s["silent"], s["n_silent"], s["silent_x"], s["n_silent_x"]) == (3, 6, 2, 5)


# ---------------------------------------------------------------- command line

def _file(tmp_path, name, rows, model="ollama:gpt-oss:20b"):
    f = tmp_path / name
    f.write_text(json.dumps({"meta": {"translator_model": model}, "rows": rows}))
    return str(f)


def test_main_default_sampling_patterns_never_count_toward_l(tmp_path, capsys):
    rows, recs = _fc_world()
    qf = tmp_path / "q.jsonl"
    qf.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    t0 = _file(tmp_path, "t0.json", [r for r in rows if r["question_id"] in ("H1-1", "D05-1", "N1-1")])
    dflt = _file(tmp_path, "def.json", rows)
    c6 = tmp_path / "c6.json"
    c6.write_text(json.dumps({"files": {f: {"row_status": {r["question_id"]: "passed" for r in rows}}
                                        for f in (t0, dflt)}}))
    out = tmp_path / "r.json"
    assert dp.main([t0, dflt, "--questions", str(qf), "--c6", str(c6), "--default-sampling", dflt,
                    "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["pooled"]["ladder_t0"]["registered"]["n"] == 1
    assert rep["pooled"]["ladder_default"]["registered"] is None
    assert len(rep["pooled"]["ladder_default"]["patterns"]) == 6
    text = capsys.readouterr().out
    assert "n = 1 distinct ladder patterns on FIRST-CONTACT at temperature 0, L = 5: not decidable" in text
    assert "C0 (SQL only)" in text


def test_main_refuses_a_c6_report_without_row_status(tmp_path):
    rows, recs = _fc_world()
    f = _file(tmp_path, "t0.json", rows)
    c6 = tmp_path / "c6.json"
    c6.write_text(json.dumps({"files": {f: {"rows": {}}}}))
    assert dp.main([f, "--c6", str(c6)]) == 2


def test_dominance_needs_one_strict_advantage_and_n_counts_first_contact_only():
    rows, recs = _fc_world()
    rows = [r for r in rows if r["question_id"] != "S2-1"] + [_row("S2-1", "S2", "wrong", empty=True)]
    rows = [r for r in rows if r["question_id"] != "N1-1"] + [_row("N1-1", "D05E", "correct", c0=True, empty=True)]
    rows.append(_row("D01-1", "D01", "wrong", c0=True))                  # a REPEAT pattern: not in n
    recs.append(_rec("D01-1", "D01"))
    reg = dp.registered_outputs(dp.pooled([_score(rows, recs, {r["question_id"]: "passed" for r in rows})]))
    assert reg["n"] == 6
    tc = reg["T-c"]
    assert tc["detection (FC patterns)"]["F"] == tc["detection (FC patterns)"]["T"] == 0.5
    assert tc["FA_q"]["F"] == tc["FA_q"]["T"] and tc["verdict"] == "not met"          # a tie is not dominance


def test_statistics_need_no_third_party_library(monkeypatch):
    """Batch 111b: scipy is not a dependency of the repository; the exact interval and the sign test are computed
    in pure Python. Reference values from scipy.stats (beta.ppf, binomtest), computed once in the sandbox."""
    import sys
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.stats", None)
    lo, hi = dp.exact_interval(9, 13)
    assert lo == pytest.approx(0.3857383382496664, abs=1e-9) and hi == pytest.approx(0.9090796054274506, abs=1e-9)
    assert dp.exact_interval(1, 232)[1] == pytest.approx(0.02378041616475457, abs=1e-9)
    assert dp.sign_test(3, 7) == pytest.approx(0.34375, abs=1e-12)
    assert "scipy" not in open(dp.__file__).read()
