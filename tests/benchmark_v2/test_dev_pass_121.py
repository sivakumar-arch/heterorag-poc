"""Batch 121: the printed dev_pass report when values are missing (n = 0 on FIRST-CONTACT). Display only: the JSON
report keeps None, and no number changes."""
from benchmark_v2 import dev_pass as dp


def _pool(fc_patterns: int) -> dict:
    pats = {}
    for i in range(fc_patterns):
        pats[("H1", f"s{i}", "empty")] = {"stratum": "FC-O", "cases": 2, "questions": [f"q{i}"],
                                           "detected": {"F": i % 2 == 0, "T": False}}
    return {"questions": {}, "rows": {}, "patterns": pats}


def _lines(pool: dict) -> list[str]:
    return dp.render_pool("POOLED", pool, True)


def test_no_first_contact_pattern_prints_none_and_not_computed():
    out = _lines(_pool(0))
    text = "\n".join(out)
    assert "None" not in text
    assert "  pattern table (no intervals): none (no FIRST-CONTACT pattern)" in out
    tc = next(x for x in out if x.startswith("  T-c at q = 5%"))
    assert tc == ("  T-c at q = 5%: not evaluable (n below L); detection F not computed, T not computed; "
                  "FA_q F not computed, T not computed")
    dc = next(x for x in out if x.startswith("  FIRST-CONTACT patterns"))
    assert dc.endswith("exact two-sided sign test p = not computed")


def test_json_report_keeps_none():
    reg = dp.registered_outputs(_pool(0))
    assert reg["n"] == 0 and reg["table"] == []
    assert reg["T-c"]["detection (FC patterns)"] == {"F": None, "T": None}
    assert reg["T-c"]["FA_q"] == {"F": None, "T": None}
    assert reg["discordant"]["sign test p (two-sided, descriptive)"] is None


def test_patterns_below_l_print_the_table_without_the_none_note():
    out = _lines(_pool(2))
    assert "  pattern table (no intervals):" in out
    assert not any("no FIRST-CONTACT pattern" in x for x in out)
    rows = [x for x in out if x.startswith("      2 cases")]
    assert len(rows) == 2
    tc = next(x for x in out if x.startswith("  T-c at q = 5%"))
    assert "detection F 0.5, T 0.0" in tc          # a zero is a number, not "not computed"
    dc = next(x for x in out if x.startswith("  FIRST-CONTACT patterns"))
    assert "F only 1, T only 0, both 0, neither 1" in dc and dc.endswith("p = 1.0")


def test_decidable_prints_no_table_line():
    out = _lines(_pool(dp.L_PATTERNS))
    assert not any(x.startswith("  pattern table") for x in out)
    assert any("decidable" in x and "not decidable" not in x for x in out)


def test_shown():
    assert dp._shown(None) == "not computed"
    assert dp._shown(0.0) == "0.0" and dp._shown(0) == "0" and dp._shown(0.25) == "0.25"
