"""Batch 116b: the bounded set of the Gemma thinking-on run (thinking_set) and its comparison (thinking_compare)."""
import csv
import hashlib
import json
import random

import pytest

from benchmark_v2 import thinking_compare as tc
from benchmark_v2 import thinking_set as ts
from benchmark_v2.dev_pass import exact_interval

OFF_META = {"planner_model": "ollama:gemma4:31b", "translator_model": "ollama:gemma4:31b", "ollama_think": "false",
            "semantic_checks": False, "complete": True, "reply_bonus": "0"}
PROV_ON = {r: {"max_tokens": m, "ollama_timeout": 1800.0, "max_retries": 1, "num_ctx": 32768, "context_refusals": 0}
           for r, m in (("planner", 6000), ("translator", 5500))}
ON_META = {**OFF_META, "ollama_think": "true", "reply_bonus": "4000", "providers": PROV_ON}


def questions():
    """40 correct and 3 not-correct first-contact questions, 2 REPEAT and 1 N1."""
    q = {}
    for i in range(43):
        t = ("H1", "H2", "H3", "H4", "S1", "S2")[i % 6]
        q[f"FC{i:02d}"] = {"question_id": f"FC{i:02d}", "template": t, "text": f"q{i}"}
    q["R1"] = {"question_id": "R1", "template": "D01", "text": "r"}
    q["R2"] = {"question_id": "R2", "template": "D05", "text": "r2"}
    q["N1"] = {"question_id": "N1", "template": "D01E", "control": "N1", "text": "n"}
    return q


def off_rows():
    rows = [{"question_id": f"FC{i:02d}", "outcome": "correct"} for i in range(40)]
    rows += [{"question_id": "FC40", "outcome": "wrong"}, {"question_id": "FC41", "outcome": "abstain_unexpected"},
             {"question_id": "FC42", "outcome": "partial_valid"}]
    rows += [{"question_id": "R1", "outcome": "wrong"}, {"question_id": "R2", "outcome": "correct"},
             {"question_id": "N1", "outcome": "wrong"}]
    return rows


def write(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj))
    return str(p)


def record(tmp_path, cases):
    """cases: (case id, file, question id, class)."""
    key = {cid: {"file": f, "question_id": q, "outcome": "wrong", "template": "H1"} for cid, f, q, _ in cases}
    kp = write(tmp_path, "k.key.json", key)
    fp = tmp_path / "form.csv"
    with open(fp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "class", "also_applies", "confidence_1_to_5", "why_quote_the_part_of_the_query"])
        for cid, _, _, cls in cases:
            w.writerow([cid, cls, "", "4", ""])
    return kp, str(fp)


# ------------------------------------------------------------------ the set

def test_the_set_is_every_not_correct_first_contact_question_and_30_drawn_from_the_sorted_correct_ids():
    s = ts.build_set(off_rows(), questions())
    assert s["first_contact"] == 43 and s["not_correct"] == ["FC40", "FC41", "FC42"]
    correct = sorted(f"FC{i:02d}" for i in range(40))
    want = sorted(random.Random(20261115).sample(correct, 30))
    assert s["correct_drawn"] == want and len(s["subset"]) == 33
    assert s["correct_pool_sha256"] == hashlib.sha256("\n".join(correct).encode()).hexdigest()
    assert s["subset_sha256"] == hashlib.sha256("\n".join(sorted(want + s["not_correct"])).encode()).hexdigest()
    assert "R1" not in s["subset"] and "N1" not in s["subset"]


def test_the_draw_does_not_depend_on_the_order_of_the_rows():
    a = ts.build_set(off_rows(), questions())
    b = ts.build_set(list(reversed(off_rows())), questions())
    assert a == b


def test_fewer_than_30_correct_questions_are_all_taken():
    rows = [{"question_id": f"FC{i:02d}", "outcome": "correct"} for i in range(5)] + [{"question_id": "FC40", "outcome": "wrong"}]
    s = ts.build_set(rows, questions())
    assert s["correct_drawn"] == [f"FC{i:02d}" for i in range(5)] and len(s["subset"]) == 6


# ------------------------------------------------------------------ the trigger and the refusals

def test_the_trigger_needs_an_adjudicated_silent_first_contact_case_of_the_gemma_off_file(tmp_path):
    q, rows = questions(), off_rows()
    off = "data/w1a_gemma4_off.json"
    kp, fp = record(tmp_path, [("S1", off, "FC40", "wrong predicate"), ("S2", "data/w1a_qwen.json", "FC41", "wrong literal")])
    assert [t["question_id"] for t in ts.trigger_cases(kp, fp, off, q, rows)] == ["FC40"]
    for cases, needle in (
        ([("S1", off, "FC40", "Oracle error: gold wrong"), ("S2", off, "FC41", "ORACLE ERROR")], "not triggered"),
        ([("S1", off, "R1", "wrong predicate")], "not triggered"),                    # REPEAT, not first-contact
        ([("S1", "data/w1a_qwen.json", "FC40", "wrong predicate")], "not triggered"),  # another rung's file
        ([("S1", off, "FC40", "wrong predicate"), ("S2", off, "FC41", "")], "not complete"),
    ):
        kp, fp = record(tmp_path, cases)
        with pytest.raises(ts.InputError, match=needle):
            ts.trigger_cases(kp, fp, off, q, rows)


def test_the_readers_ambiguous_wording_class_does_not_remove_a_case_from_the_trigger(tmp_path):
    """Batch 116c: the readers' class "ambiguous wording" is descriptive only (v1.8 item 81). A case so labelled,
    whose answer matches no stored alternative reading, still triggers the run."""
    q, rows = questions(), off_rows()
    off = "data/w1a_gemma4_off.json"
    kp, fp = record(tmp_path, [("S1", off, "FC40", "Other: ambiguous wording")])
    assert [t["question_id"] for t in ts.trigger_cases(kp, fp, off, q, rows)] == ["FC40"]


def test_a_case_removed_by_the_ambiguity_rule_does_not_trigger(tmp_path):
    """The mechanical rule (ambiguity.match on the thinking-off row) removes a case whatever the reader wrote."""
    from benchmark_v2.run_slice import answer_digest
    from heterorag.federation.answer import Answer
    q = questions()
    q["FC40"] = {**q["FC40"], "template": "H2", "answer_type": "ids", "gold": [1, 2, 3],
                 "alt_golds": {"exclusive": [1, 2]}, "alt_differs": {"exclusive": True}}
    rows = [dict(r, answer_digest=answer_digest(Answer("ids", [1, 2]))) if r["question_id"] == "FC40" else r
            for r in off_rows()]
    off = "data/w1a_gemma4_off.json"
    kp, fp = record(tmp_path, [("S1", off, "FC40", "wrong predicate")])
    with pytest.raises(ts.InputError, match="not triggered"):
        ts.trigger_cases(kp, fp, off, q, rows)
    rows[40]["answer_digest"] = answer_digest(Answer("ids", [1]))                  # no stored reading: it counts
    assert [t["question_id"] for t in ts.trigger_cases(kp, fp, off, q, rows)] == ["FC40"]


@pytest.mark.parametrize("change,needle", [
    ({"planner_model": "ollama:gemma4:31b-it-q8_0"}, "planner_model"),
    ({"ollama_think": "true"}, "thinking must be off"),
    ({"semantic_checks": True}, "checks were on"),
    ({"reply_bonus": "4000"}, "reply_bonus"),
    ({"complete": False}, "not complete"),
])
def test_the_set_refuses_a_file_that_is_not_the_gemma_thinking_off_run(tmp_path, change, needle):
    p = write(tmp_path, "off.json", {"meta": {**OFF_META, **change}, "rows": off_rows()})
    with pytest.raises(ts.InputError, match=needle):
        ts.load_off(p)


def test_the_cli_writes_the_subset_and_the_manifest_and_never_overwrites(tmp_path, capsys):
    q = questions()
    qf = tmp_path / "q.jsonl"
    qf.write_text("\n".join(json.dumps(r) for r in q.values()))
    off = write(tmp_path, "w1a_gemma4_off.json", {"meta": OFF_META, "rows": off_rows()})
    kp, fp = record(tmp_path, [("S1", off, "FC40", "vacuous bind")])
    out = str(tmp_path / "set.jsonl")
    args = ["--off", off, "--questions", str(qf), "--key", kp, "--form", fp, "--out", out]
    assert ts.main(args) == 0
    text = capsys.readouterr().out
    man = json.loads((tmp_path / "set.jsonl.manifest.json").read_text())
    assert man["trigger_cases"][0]["question_id"] == "FC40" and man["subset_sha256"] in text
    assert man["correct_pool_sha256"] in text and len((tmp_path / "set.jsonl").read_text().splitlines()) == 33
    assert ts.main(args) == 2 and "already exists" in capsys.readouterr().err


# ------------------------------------------------------------------ the comparison

def manifest():
    return ts.build_set(off_rows(), questions())


def on_rows(man, changes):
    off = {r["question_id"]: r["outcome"] for r in off_rows()}
    rows = []
    for q in man["subset"]:
        r = {"question_id": q, "outcome": off[q], "limit_stops": 0}
        r.update(changes.get(q, {}))
        rows.append(r)
    return rows


def test_fixed_broken_and_limit_stops_are_counted_as_registered():
    man = manifest()
    drawn = man["correct_drawn"]
    changes = {"FC40": {"outcome": "correct"},                                  # fixed
               "FC41": {"outcome": "wrong", "limit_stops": 1},                 # not correct, a limit stop
               drawn[0]: {"outcome": "wrong"}, drawn[1]: {"outcome": "partial_valid"},   # broken (D5: flagged counts)
               drawn[2]: {"outcome": "abstain_unexpected", "context_refusal": True}}     # limit stop, not broken
    res = tc.compare(off_rows(), on_rows(man, changes), man)
    assert res["fixed"]["k"] == 1 and res["fixed"]["n"] == 3 and res["fixed"]["not_fixed_limit_stop"] == ["FC41"]
    assert res["broken"]["k"] == 2 and res["broken"]["n"] == 30
    assert res["broken"]["limit_stop_not_counted"] == [drawn[2]]
    assert res["broken"]["ci"] == list(exact_interval(2, 30))
    assert set(res["limit_stops"]) == {"FC41", drawn[2]} and "descriptive" in res["status"]


def test_none_broken_gives_the_exact_upper_limit_of_11_6_percent():
    man = manifest()
    res = tc.compare(off_rows(), on_rows(man, {}), man)
    assert res["broken"]["k"] == 0 and round(100 * res["broken"]["ci"][1], 1) == 11.6
    assert "0 of 30" in tc.render(res)


@pytest.mark.parametrize("change,needle", [
    ({"ollama_think": "false"}, "thinking must be on"),
    ({"reply_bonus": "0"}, "reply_bonus"),
    ({"providers": {**PROV_ON, "planner": {**PROV_ON["planner"], "max_tokens": 2000}}}, "planner reply limit"),
    ({"providers": {**PROV_ON, "translator": {**PROV_ON["translator"], "ollama_timeout": 600.0}}}, "Ollama timeout"),
    ({"providers": {**PROV_ON, "planner": {**PROV_ON["planner"], "max_retries": 8}}}, "retries"),
    ({"translator_model": "ollama:gemma4:31b-it-q8_0"}, "translator_model"),
])
def test_the_comparison_refuses_a_thinking_on_file_not_run_as_registered(tmp_path, change, needle):
    man = manifest()
    p = write(tmp_path, "on.json", {"meta": {**ON_META, **change}, "rows": on_rows(man, {})})
    with pytest.raises(ts.InputError, match=needle):
        tc.load_on(p)


def test_the_comparison_refuses_other_questions_or_another_off_file():
    man = manifest()
    with pytest.raises(ts.InputError, match="must be the same"):
        tc.compare(off_rows(), on_rows(man, {})[:-1], man)
    other = [dict(r, outcome="correct") if r["question_id"] == "FC40" else r for r in off_rows()]
    with pytest.raises(ts.InputError, match="not the one the manifest was drawn from"):
        tc.compare(other, on_rows(man, {}), man)


def test_the_comparison_cli_runs_end_to_end(tmp_path, capsys):
    man = manifest()
    off = write(tmp_path, "off.json", {"meta": OFF_META, "rows": off_rows()})
    on = write(tmp_path, "on.json", {"meta": ON_META, "rows": on_rows(man, {"FC40": {"outcome": "correct"}})})
    mp = write(tmp_path, "m.json", man)
    assert tc.main(["--off", off, "--on", on, "--manifest", mp]) == 0
    out = capsys.readouterr().out
    assert "Fixed: 1 of 3" in out and "Broken: 0 of 30" in out


def test_a_key_case_whose_question_is_not_in_the_thinking_off_file_refuses(tmp_path):
    """The ambiguity rule needs the thinking-off row; a key that names a question the file lacks is refused."""
    q = questions()
    rows = [r for r in off_rows() if r["question_id"] != "FC40"]
    off = "data/w1a_gemma4_off.json"
    kp, fp = record(tmp_path, [("S1", off, "FC40", "wrong predicate")])
    with pytest.raises(ts.InputError, match="FC40 is not in"):
        ts.trigger_cases(kp, fp, off, q, rows)
