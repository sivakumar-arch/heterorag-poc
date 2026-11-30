"""Batch 123 (build item 11): fresh-set generation.

Runs on the synthetic oracle (``world`` fixture) with the real D templates at the scaled thresholds of the class D
tests (T = 10, H = 40). The registered constants are checked as values; the end-to-end runs patch them to the
synthetic setting.
"""
import json
from pathlib import Path

import pytest

from benchmark_v2 import catalogue_d, fresh_set, pool_counts, questions
from tests.benchmark_v2.test_questions import world  # noqa: F401  (fixture)

T, H = 10, 40
TOY_COUNTS = {"D01": 3, "D05": 3, "D07": 2}


def _write_jsonl(path: Path, records) -> Path:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    return path


@pytest.fixture()
def dev_dir(world, tmp_path):
    """A dev directory with one dev question file generated on the synthetic oracle (another seed)."""
    _, db, _ = world
    recs, _ = questions.build_records(catalogue_d.TEMPLATES, db, seed=11, per_template=4, t_independent=T,
                                      h_cap=H)
    d = tmp_path / "data"
    d.mkdir()
    p = _write_jsonl(d / "questions_v2_dev_toy.jsonl", recs)
    return d, {p.name: fresh_set.sha256_file(p)}, recs


@pytest.fixture()
def patched(monkeypatch, dev_dir):
    d, registered, recs = dev_dir
    monkeypatch.setattr(fresh_set, "FRESH_COUNTS", dict(TOY_COUNTS))
    monkeypatch.setattr(fresh_set, "FRESH_T", T)
    monkeypatch.setattr(fresh_set, "FRESH_H", H)
    monkeypatch.setattr(fresh_set, "DEV_FILES", dict(registered))
    return d, recs


# ------------------------------------------------------------------ registered constants

def test_registered_counts_seed_prefix_and_thresholds():
    assert fresh_set.FRESH_SEED == 20261130
    assert fresh_set.FRESH_COUNTS == {"H1": 30, "H2": 30, "H3": 30, "H4": 12, "S1": 30, "S2": 30,
                                      "D01E": 20, "D05E": 20, "D01": 50, "D05": 50, "D07": 25, "D04": 5}
    assert sum(fresh_set.FRESH_COUNTS.values()) == 332                    # 162 first-contact + 40 N1 + 130 REPEAT
    assert fresh_set.ID_PREFIX == "F-"
    assert (fresh_set.FRESH_T, fresh_set.FRESH_H) == (200, 10_000)


def test_registered_templates_exist_and_none_is_test_split():
    ts = fresh_set.templates_for(fresh_set.FRESH_COUNTS)
    assert sorted(t.id for t in ts) == sorted(fresh_set.FRESH_COUNTS)
    assert all(t.split != "test" for t in ts)
    with pytest.raises(fresh_set.Refused):
        fresh_set.templates_for({"NOPE": 1})


@pytest.mark.parametrize("flag", ["--seed", "--per-template", "--only", "--include-test", "--exclude",
                                  "--t-independent", "--h-cap"])
def test_command_line_has_no_option_that_changes_the_draw(flag, tmp_path):
    with pytest.raises(SystemExit) as e:
        fresh_set.main(["--oracle", "x", "--out", str(tmp_path / "f.jsonl"), flag, "1"])
    assert e.value.code == 2


# ------------------------------------------------------------------ the draw

def _keys(recs):
    return {(r["template"], pool_counts.key(r["template"], r["params"], r.get("stratum"))) for r in recs}


def test_no_fresh_question_has_a_dev_key_and_the_pool_adds_up(world, dev_dir):
    _, db, _ = world
    d, _, dev_recs = dev_dir
    excluded, _ = pool_counts.excluded_keys([str(p) for p in d.glob("*.jsonl")], questions.oracle_fingerprint(db))
    recs, reports = fresh_set.generate(db, TOY_COUNTS, 5, excluded, T, H)
    assert recs
    assert not (_keys(recs) & _keys(dev_recs))
    for r in reports:
        ex = r.rejected.get(questions.EXCLUDED_RULE_B, 0)
        assert r.pool == r.passing - ex
        assert r.accepted <= r.pool
    assert sum(r.rejected.get(questions.EXCLUDED_RULE_B, 0) for r in reports) > 0   # the exclusion acted


def test_the_pool_equals_the_pool_counts_pool(world, dev_dir):
    _, db, _ = world
    d, _, _ = dev_dir
    excluded, _ = pool_counts.excluded_keys([str(p) for p in d.glob("*.jsonl")], questions.oracle_fingerprint(db))
    _, reports = fresh_set.generate(db, TOY_COUNTS, 5, excluded, T, H)
    by_id = {t.id: t for t in catalogue_d.TEMPLATES}
    for r in reports:
        c = pool_counts.count(by_id[r.template], questions.Ctx(db, 5, T, H), excluded.get(r.template, set()), T, H)
        assert (r.candidates, r.passing, r.pool) == (c["candidates"], c["passing_check_gold"], c["pool"])


def test_ids_carry_the_prefix_and_are_unique(world, dev_dir):
    _, db, _ = world
    recs, _ = fresh_set.generate(db, TOY_COUNTS, 5, {}, T, H)
    ids = [r["question_id"] for r in recs]
    assert ids and all(i.startswith("F-") for i in ids)
    assert len(set(ids)) == len(ids)
    assert all(i.rsplit("-", 1)[1].isdigit() for i in ids)                # the number is still the last segment


def test_generation_is_deterministic(world):
    _, db, _ = world
    a, _ = fresh_set.generate(db, TOY_COUNTS, 5, {}, T, H)
    b, _ = fresh_set.generate(db, TOY_COUNTS, 5, {}, T, H)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_dev_path_of_the_generator_is_unchanged(world):
    _, db, _ = world
    recs, reports = questions.build_records(catalogue_d.TEMPLATES, db, seed=11, per_template=2, t_independent=T,
                                            h_cap=H)
    assert all("-" in r["question_id"] and not r["question_id"].startswith("F-") for r in recs)
    assert all(questions.EXCLUDED_RULE_B not in r.rejected for r in reports)


# ------------------------------------------------------------------ the registered dev files

def test_dev_files_accepted_when_all_match(dev_dir):
    d, registered, recs = dev_dir
    got = fresh_set.check_dev_files(d, registered)
    assert [(n, s) for n, s, _ in got] == sorted(registered.items())
    assert got[0][2] == len(recs)


def test_empty_registered_list_is_refused(dev_dir):
    d, _, _ = dev_dir
    with pytest.raises(fresh_set.Refused, match="empty"):
        fresh_set.check_dev_files(d, {})


def test_missing_registered_file_is_refused(dev_dir):
    d, registered, _ = dev_dir
    with pytest.raises(fresh_set.Refused, match="missing"):
        fresh_set.check_dev_files(d, {**registered, "questions_v2_dev_gone.jsonl": "0" * 64})


def test_changed_registered_file_is_refused(dev_dir):
    d, registered, _ = dev_dir
    (name,) = registered
    with open(d / name, "a") as f:
        f.write("\n")                                                   # one byte more: same questions, other hash
    with pytest.raises(fresh_set.Refused, match="sha256"):
        fresh_set.check_dev_files(d, registered)


def test_unregistered_dev_file_is_refused(dev_dir):
    d, registered, _ = dev_dir
    (d / "questions_v2_dev_new_probe.jsonl").write_text("")
    with pytest.raises(fresh_set.Refused, match="not registered"):
        fresh_set.check_dev_files(d, registered)


def test_test_named_registered_file_is_refused(dev_dir):
    d, _, _ = dev_dir
    with pytest.raises(fresh_set.Refused, match="test"):
        fresh_set.check_dev_files(d, {"questions_v2_dev_test.jsonl": "0" * 64})


# ------------------------------------------------------------------ the command line, end to end

def test_main_writes_the_set_and_the_report(world, patched, tmp_path, capsys):
    _, _, db_path = world
    d, dev_recs = patched
    out = tmp_path / "questions_v2_fresh.jsonl"
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(out), "--dev-dir", str(d)]) == 0
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert recs and all(r["question_id"].startswith("F-") for r in recs)
    assert all(r["seed"] == 20261130 for r in recs)
    assert not (_keys(recs) & _keys(dev_recs))
    report = (tmp_path / "questions_v2_fresh.jsonl.report.txt").read_text()
    for needle in ("seed 20261130", f"generator {questions.GENERATOR_VERSION}", "oracle fingerprint",
                   "questions_v2_dev_toy.jsonl", fresh_set.DEV_FILES["questions_v2_dev_toy.jsonl"],
                   "rule b", "pool", fresh_set.sha256_file(out), "id prefix F-"):
        assert needle in report, needle


def test_main_refuses_an_existing_output_and_writes_nothing(world, patched, tmp_path, capsys):
    _, _, db_path = world
    d, _ = patched
    out = tmp_path / "questions_v2_fresh.jsonl"
    out.write_text("keep me\n")
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(out), "--dev-dir", str(d)]) == 2
    assert out.read_text() == "keep me\n"
    assert not (tmp_path / "questions_v2_fresh.jsonl.report.txt").exists()


def test_main_refuses_an_existing_report(world, patched, tmp_path):
    _, _, db_path = world
    d, _ = patched
    out = tmp_path / "questions_v2_fresh.jsonl"
    rep = tmp_path / "questions_v2_fresh.jsonl.report.txt"
    rep.write_text("old report\n")
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(out), "--dev-dir", str(d)]) == 2
    assert not out.exists() and rep.read_text() == "old report\n"


@pytest.mark.parametrize("name", ["questions_v2_dev_fresh.jsonl", "questions_v2_test_fresh.jsonl"])
def test_main_refuses_a_dev_or_test_like_output_name(world, patched, tmp_path, name):
    _, _, db_path = world
    d, _ = patched
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(tmp_path / name), "--dev-dir", str(d)]) == 2
    assert not (tmp_path / name).exists()


def test_main_refuses_when_a_dev_file_changed(world, patched, tmp_path):
    _, _, db_path = world
    d, _ = patched
    with open(d / "questions_v2_dev_toy.jsonl", "a") as f:
        f.write("\n")
    out = tmp_path / "questions_v2_fresh.jsonl"
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(out), "--dev-dir", str(d)]) == 2
    assert not out.exists()


def test_main_refuses_an_unregistered_dev_file(world, patched, tmp_path):
    _, _, db_path = world
    d, _ = patched
    (d / "questions_v2_dev_extra.jsonl").write_text("")
    out = tmp_path / "questions_v2_fresh.jsonl"
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(out), "--dev-dir", str(d)]) == 2
    assert not out.exists()


def test_main_refuses_while_the_registered_list_is_empty(world, monkeypatch, tmp_path, capsys):
    _, _, db_path = world
    monkeypatch.setattr(fresh_set, "DEV_FILES", {})
    out = tmp_path / "questions_v2_fresh.jsonl"
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(out), "--dev-dir", str(tmp_path)]) == 2
    assert "DEV_FILES" in capsys.readouterr().err and not out.exists()


def test_main_stops_on_a_test_split_record_in_a_dev_file(world, patched, tmp_path):
    _, _, db_path = world
    d, _ = patched
    p = d / "questions_v2_dev_toy.jsonl"
    with open(p, "a") as f:
        f.write(json.dumps({"template": "D01", "split": "test", "params": {}}) + "\n")
    fresh_set.DEV_FILES["questions_v2_dev_toy.jsonl"] = fresh_set.sha256_file(p)   # registered as it now is
    out = tmp_path / "questions_v2_fresh.jsonl"
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(out), "--dev-dir", str(d)]) == 2
    assert not out.exists()
