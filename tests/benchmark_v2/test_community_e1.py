"""Batch E1 (extension pre-registration v0.2, section 2b): community profiles.

Checks that the ``stats`` profile holds the values that were in the code at the tag ``cp1c-lite-freeze``, that every
command without ``--community`` behaves as at the tag (the rest of the suite runs unchanged), that ``use`` rebinds
every copy of a profile value (``catalogue_fc`` imports ``EXCLUDED_WORDS`` from ``catalogue_n1`` by name), that a
command run directly with ``python -m`` follows the profile, and the refusals. Runs on the synthetic oracle only; no
store, model or result file is read (acceptance test 4).
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from benchmark_v2 import (catalogue_fc as fc, catalogue_n1, community, fresh_set, oracle_sample,
                          pool_counts, questions, reading_sheet)
from tests.benchmark_v2.test_fresh_set_123 import REGISTERED_DEV_FILES
from tests.benchmark_v2.test_oracle_sample import fresh_like
from tests.benchmark_v2.test_questions import world  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[2]
T, H = 10, 40
TOY_COUNTS = {"D01": 3, "D05": 3, "D07": 2}


@pytest.fixture(autouse=True)
def back_to_stats():
    """Every test leaves the stats profile active, as at import."""
    yield
    community.use("stats")


# ------------------------------------------------------------------ the stats profile holds the tag's values

def test_stats_profile_holds_the_values_of_the_tag():
    p = community.STATS
    assert p.name == "stats" and p.oracle_fingerprint == "5723274bb899b21a"
    assert p.h1_excluded_years == (2009,) and p.h1_fallback == ()
    assert p.h4_years == (2010, 2011, 2012, 2024) and p.h4p_years == (2011, 2024)
    assert p.h2_excluded == {"multicolinearity": "misspelling"}
    assert p.h3_excluded == {"coeffcients": "misspelling", "seperately": "misspelling"}
    assert p.n1_excluded_words == {"jbowman": "site user name", "ttnphns": "site user name",
                                   "noredirect": "URL fragment", "aswell": "misspelling", "beacuse": "misspelling",
                                   "beeing": "misspelling", "wanna": "slang", "setosa": "data value (iris species)"}
    assert p.word_sample_seed == 20261126
    assert p.fresh_seed == 20261130 and p.id_prefix == "F-" and p.rule_b is True
    assert p.fresh_counts == {"H1": 30, "H2": 30, "H3": 30, "H4": 12, "S1": 30, "S2": 30,
                              "D01E": 20, "D05E": 20, "D01": 50, "D05": 50, "D07": 25, "D04": 5}
    assert p.dev_files == REGISTERED_DEV_FILES
    assert p.sample_seed == 20261128 and p.sample_h1 == (5, 3) and p.sample_n1_per_cell == 5
    r1, siva = "unrelated reader 1", "Siva"
    assert p.sample_quotas == {"H1": (8, r1), "H2": (8, r1), "H3": (8, r1), "H4": (8, r1), "S1": (8, siva),
                               "S2": (8, siva), "N1": (10, siva), "D01": (5, siva), "D05": (5, siva),
                               "D07": (5, siva), "D04": (5, siva)}
    assert sum(q for q, _ in p.sample_quotas.values()) == 78
    assert p.complete


def test_module_values_at_import_are_the_stats_values():
    for (m, a), v in community.bound_values(community.STATS).items():
        assert getattr(sys.modules[f"benchmark_v2.{m}"], a) == v, (m, a)
    assert fc.H1.fallback == ()
    assert reading_sheet.FRESH_PREFIX == "F-" and reading_sheet.COMMUNITY == "stats"


# ------------------------------------------------------------------ the extension profile

def test_electronics_profile_holds_the_values_v0_2_fixes_and_leaves_the_derived_ones_open():
    p = community.ELECTRONICS
    assert p.undecided() == []
    assert p.complete
    assert (p.fresh_seed, p.word_sample_seed, p.sample_seed) == (20261214, 20261214, 20261215)
    assert p.id_prefix == "X-" and p.rule_b is False and p.dev_files == {}
    assert p.fresh_counts == {"H1": 30, "H2": 30, "H3": 30, "H4": 12, "S1": 30, "S2": 30, "D01E": 20, "D05E": 20}
    assert sum(p.fresh_counts.values()) == 202
    assert sum(q for q, _ in p.sample_quotas.values()) == 28
    assert all(c == "Siva" for _, c in p.sample_quotas.values())
    assert p.sample_h1 == (2, 2) and p.sample_n1_per_cell == 2
    assert p.h1_fallback == (("over-cap", "within-cap"),) and p.h4p_years == ()
    assert {"D01", "D05", "D07", "D04"}.isdisjoint(p.fresh_counts)          # no REPEAT stratum (section 6)


# ------------------------------------------------------------------ use() rebinds every copy

def _container_ids() -> dict[int, tuple[str, str]]:
    """id -> (module, attribute) of every tuple or dict a binding holds now."""
    out = {}
    for (m, a) in community.bound_values(community.STATS):
        v = getattr(sys.modules[f"benchmark_v2.{m}"], a)
        if isinstance(v, (tuple, dict)) and v:
            out[id(v)] = (m, a)
    return out


def test_electronics_values_decided_on_2026_12_15_and_16():
    p = community.ELECTRONICS
    assert p.oracle_fingerprint == "929b25492b92940d"
    assert p.h1_excluded_years == () and p.h4_years == (2009, 2010, 2011, 2024)
    assert p.h2_excluded == {}
    assert p.h3_excluded == {"amplfier": "misspelling", "aprox": "misspelling", "conected": "misspelling",
                             "equivelant": "misspelling", "speced": "misspelling"}
    assert set(p.h3_excluded.values()) <= {"misspelling", "site user name", "URL fragment", "slang", "data value"}
    assert p.n1_excluded_words == {
        "apreciate": "misspelling", "apreciated": "misspelling", "aswell": "misspelling", "beeing": "misspelling",
        "begginer": "misspelling", "beleive": "misspelling", "sould": "misspelling", "tryed": "misspelling",
        "brhans": "site user name", "gclid": "URL fragment", "szlcsc": "URL fragment", "webdocs": "URL fragment",
        "wwwproducts": "URL fragment", "symlink": "URL fragment", "gonna": "slang"}
    assert set(p.n1_excluded_words.values()) <= {"misspelling", "site user name", "URL fragment", "slang",
                                                  "data value"}            # study 1's categories only (v0.2)
    assert list(p.h4_years) == sorted(p.h4_years)                        # ascending, as study 1


def test_use_rebinds_every_copy_of_a_value_in_every_loaded_module():
    before = _container_ids()
    p = community.use("electronics")
    for (m, a), v in community.bound_values(p).items():
        assert getattr(sys.modules[f"benchmark_v2.{m}"], a) == v, (m, a)
    stale = []
    for name, mod in list(sys.modules.items()):
        if not name.startswith("benchmark_v2."):
            continue
        for attr, val in vars(mod).items():
            if isinstance(val, (tuple, dict)) and id(val) in before:
                stale.append((name, attr, before[id(val)]))
    assert stale == []
    assert fc.EXCLUDED_WORDS == community.ELECTRONICS.n1_excluded_words == catalogue_n1.EXCLUDED_WORDS
    assert fc.H4_YEARS == (2009, 2010, 2011, 2024) and fc.H1_EXCLUDED_YEARS == () and fc.H2_EXCLUDED == {}
    assert fresh_set.ID_PREFIX == "X-" and oracle_sample.SEED == 20261215 and reading_sheet.COMMUNITY == "electronics"


def test_use_sets_the_h1_top_up_everywhere_the_template_is_reached_and_stats_restores_it():
    community.use("electronics")
    want = (("over-cap", "within-cap"),)
    assert fc.H1.fallback == want
    assert [t.fallback for t in fc.TEMPLATES if t.id == "H1"] == [want]
    assert [t.fallback for t in pool_counts.FC_TEMPLATES if t.id == "H1"] == [want]
    assert [t.fallback for t in questions.all_templates() if t.id == "H1"] == [want]
    community.use("stats")
    assert fc.H1.fallback == () and [t.fallback for t in questions.all_templates() if t.id == "H1"] == [()]
    assert [t.id for t in fc.TEMPLATES] == ["S1", "S2", "H2", "H1", "H3", "H4"]


def test_use_stats_after_another_profile_restores_every_value():
    community.use("electronics")
    community.use("stats")
    for (m, a), v in community.bound_values(community.STATS).items():
        assert getattr(sys.modules[f"benchmark_v2.{m}"], a) == v, (m, a)


def test_changing_a_module_value_does_not_change_the_profile():
    fresh_set.DEV_FILES["x"] = "y"
    assert "x" not in community.STATS.dev_files


def test_h4p_without_years_gives_no_candidate(world):
    _, db, _ = world
    community.use("electronics")
    c = questions.Ctx(db, 1, T, H)
    assert fc.h4p_sample(c, 5) == []
    assert c.notes["H4P not defined for this community profile"] == 1


def test_unknown_profile_is_refused():
    with pytest.raises(ValueError):
        community.use("nosuchsite")


# ------------------------------------------------------------------ the oracle guard

def test_oracle_problem_rules():
    stats, el = community.STATS, replace(community.ELECTRONICS, oracle_fingerprint="e1e1e1e1e1e1e1e1")
    assert community.oracle_problem(stats, "5723274bb899b21a", True) is None
    assert "not the one registered" in community.oracle_problem(stats, "0000000000000000", True)
    unregistered = replace(community.ELECTRONICS, oracle_fingerprint=None)
    assert community.oracle_problem(unregistered, "0000000000000000", True) is None             # not yet registered
    assert "not the one registered" in community.oracle_problem(community.ELECTRONICS, "0000000000000000", True)
    assert community.oracle_problem(stats, "0000000000000000", False) is None                  # unregistered oracle
    assert community.oracle_problem(stats, None, False) is None
    profiles = dict(community.PROFILES, electronics=el)
    old = community.PROFILES
    try:
        community.PROFILES = profiles
        msg = community.oracle_problem(stats, "e1e1e1e1e1e1e1e1", False)
        assert msg and "--community electronics" in msg
        assert community.oracle_problem(el, "e1e1e1e1e1e1e1e1", True) is None
    finally:
        community.PROFILES = old


def _register(monkeypatch, profile):
    monkeypatch.setitem(community.PROFILES, profile.name, profile)


def test_fresh_set_without_the_option_refuses_an_oracle_registered_for_another_profile(world, tmp_path, monkeypatch):
    _, db, db_path = world
    fp = questions.oracle_fingerprint(db)
    _register(monkeypatch, replace(community.ELECTRONICS, oracle_fingerprint=fp))
    out = tmp_path / "f.jsonl"
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(out), "--dev-dir", str(tmp_path)]) == 2
    assert not out.exists()


def test_fresh_set_refuses_an_incomplete_profile_and_a_foreign_oracle(world, tmp_path, monkeypatch, capsys):
    _, _, db_path = world
    out = tmp_path / "f.jsonl"
    _incomplete_toy(monkeypatch)
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(out), "--community", "toy"]) == 2
    assert "incomplete" in capsys.readouterr().err and not out.exists()
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(out), "--community", "electronics"]) == 2
    assert "not the one registered" in capsys.readouterr().err and not out.exists()
    other = replace(community.ELECTRONICS, name="other", oracle_fingerprint="0123456789abcdef", h1_excluded_years=(),
                    h4_years=(), h2_excluded={}, h3_excluded={}, n1_excluded_words={})
    _register(monkeypatch, other)
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(out), "--community", "other"]) == 2
    assert "not the one registered" in capsys.readouterr().err and not out.exists()


def test_fresh_set_with_a_complete_profile_and_rule_b_off(world, tmp_path, monkeypatch, capsys):
    _, db, db_path = world
    fp = questions.oracle_fingerprint(db)
    toy = replace(community.ELECTRONICS, name="toy", oracle_fingerprint=fp, h1_excluded_years=(), h4_years=(),
                  h2_excluded={}, h3_excluded={}, n1_excluded_words={}, fresh_counts=dict(TOY_COUNTS),
                  fresh_seed=777)
    _register(monkeypatch, toy)
    monkeypatch.setattr(fresh_set, "FRESH_T", T)
    monkeypatch.setattr(fresh_set, "FRESH_H", H)
    out = tmp_path / "x1_toy_fresh.jsonl"
    # no dev directory is read with rule (b) off: a missing directory does not matter
    assert fresh_set.main(["--oracle", str(db_path), "--out", str(out), "--community", "toy",
                           "--dev-dir", str(tmp_path / "absent")]) == 0
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(recs) == sum(TOY_COUNTS.values()) and all(r["question_id"].startswith("X-") for r in recs)
    want, _ = fresh_set.generate(db, TOY_COUNTS, 777, {}, T, H)
    assert out.read_text() == "".join(json.dumps(r, sort_keys=True) + "\n" for r in want)
    report = Path(str(out) + ".report.txt").read_text()
    assert "community profile toy" in report and "rule (b): off" in report and "id prefix X-" in report


# ------------------------------------------------------------------ oracle sample, run as python -m

def test_oracle_sample_run_directly_follows_the_profile(tmp_path):
    q = tmp_path / "x1_questions.jsonl"
    recs = [dict(r, oracle=community.ELECTRONICS.oracle_fingerprint) for r in fresh_like()]
    q.write_text("".join(json.dumps(r) + "\n" for r in recs))
    out = tmp_path / "x1_sample.jsonl"
    r = subprocess.run([sys.executable, "-m", "benchmark_v2.oracle_sample", "--questions", str(q), "--out", str(out),
                        "--community", "electronics"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "seed 20261215" in r.stdout and "community profile electronics" in r.stdout
    chosen = [json.loads(x) for x in out.read_text().splitlines()]
    by_shape = {}
    for c in chosen:
        by_shape.setdefault(c["oracle_check"]["shape"], []).append(c)
    assert {s: len(v) for s, v in by_shape.items()} == {s: 4 for s in ("H1", "H2", "H3", "H4", "S1", "S2", "N1")}
    assert all(c["oracle_check"]["checker"] == "Siva" and c["oracle_check"]["seed"] == 20261215 for c in chosen)
    h1 = by_shape["H1"]
    over = [c for c in h1 if c["stratum"] == "over-cap"]
    assert len(over) == 2 and len({c["params"]["year"] for c in over}) == 2
    assert len({c["params"]["year"] for c in by_shape["H4"]}) == 4                       # one per year
    n1 = {(c["template"], c["empty_at"] == "final") for c in by_shape["N1"]}
    assert len(n1) == 4                                                                    # one per cell


def test_oracle_sample_stats_default_is_unchanged_in_process():
    recs = fresh_like()
    a, _ = oracle_sample.select(recs, oracle_sample.SEED)
    community.use("electronics")
    community.use("stats")
    b, _ = oracle_sample.select(recs, oracle_sample.SEED)
    assert a == b and len(a) == 78


# ------------------------------------------------------------------ reading sheet and word lists

def test_reading_sheet_names_the_profile_community_and_prefix():
    html = reading_sheet.render_html([], False, False, "fp")
    assert "&ldquo;stats&rdquo; community" in html
    community.use("electronics")
    html = reading_sheet.render_html([], False, False, "fp")
    assert "&ldquo;electronics&rdquo; community" in html and reading_sheet.FRESH_PREFIX == "X-"


def _incomplete_toy(monkeypatch):
    """A profile as the extension's was before its section 5 values were decided (no oracle registered)."""
    toy = replace(community.ELECTRONICS, name="toy", oracle_fingerprint=None, h1_excluded_years=None, h4_years=None,
                  h2_excluded=None, h3_excluded=None, n1_excluded_words=None)
    _register(monkeypatch, toy)
    return toy


def test_word_lists_with_an_incomplete_profile_use_empty_exclusions(world, tmp_path, monkeypatch, capsys):
    _, _, db_path = world
    _incomplete_toy(monkeypatch)
    out = tmp_path / "x1_n1_words.tsv"
    assert catalogue_n1.main(["--oracle", str(db_path), "--out", str(out), "--community", "toy"]) == 0
    assert "INCOMPLETE" in capsys.readouterr().out and out.exists()
    out2 = tmp_path / "x1_h2_words.tsv"
    assert fc.main(["--oracle", str(db_path), "--words", "H2", "--out", str(out2), "--community", "toy"]) == 0
    assert out2.exists()


def test_a_registered_profile_refuses_another_oracle_in_the_word_lists(world, tmp_path, capsys):
    _, _, db_path = world
    out = tmp_path / "x1_n1_words_refused.tsv"
    assert catalogue_n1.main(["--oracle", str(db_path), "--out", str(out), "--community", "electronics"]) == 2
    assert "not the one registered" in capsys.readouterr().err and not out.exists()


def test_pool_counts_with_a_profile_keeps_its_json_and_names_the_profile(world, tmp_path, monkeypatch, capsys):
    _, _, db_path = world
    _incomplete_toy(monkeypatch)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    args = ["--db", str(db_path), "--templates", "D01", "D07", "--t-independent", str(T), "--h-cap", str(H)]
    assert pool_counts.main(args + ["--out", str(a)]) == 0
    assert pool_counts.main(args + ["--out", str(b), "--community", "toy"]) == 0
    assert a.read_text() == b.read_text()            # the REPEAT templates read no profile value; the JSON is unchanged
    assert "community profile toy" in capsys.readouterr().out
