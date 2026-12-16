"""Community profiles (batch E1 of the extension; extension pre-registration v0.2, sections 2a, 2b, 5 and 6).

Study 1 generated its questions from one community, the Stack Exchange "stats" site. A few values of the generator
and its tools belong to that community's data (years, word exclusion lists, the reading sheet's text) or to the
registered study 1 draw (seeds, counts, id prefix, dev files). Batch E1 moves exactly those values here, into one
profile per community, so that the generator can serve a second community without any other change. Everything
else (templates, thresholds, rules, gold functions, the system under test) is the same for every profile.

The ``stats`` profile holds the values that were in the code at the tag ``cp1c-lite-freeze``, unchanged; it is the
default, so every study 1 command gives what it gave at the tag. Acceptance tests 2, 2b and 2c of v0.2 (fresh set,
oracle sample, pool counts on the ``stats`` oracle) check that on Siva's data.

A second profile starts with the values v0.2 fixes in advance (seeds, counts, prefix, sample design, rule (b) off).
The values derived from its data by the rules of v0.2 section 5 (H1 and H4 years, the three word exclusion lists)
and the fingerprint of its oracle are ``None`` until they are decided; they are filled before the tag
``cp1c-ext-freeze``. Until then the profile is incomplete: the word-list commands and ``pool_counts`` run with
empty lists and print that the profile is incomplete; ``fresh_set`` refuses.

Selection: the commands that read these values take ``--community NAME`` and then call ``use(NAME)`` before anything
else. Without the option a command runs exactly as at the tag, on the active profile (``stats`` unless ``use`` was
called), except that it refuses an oracle whose fingerprint is registered for another profile (``oracle_problem``):
a command run on the second community's oracle without ``--community`` stops instead of using the ``stats`` values.
With the option it refuses an oracle other than the one registered for the profile, once that is registered.
``use`` rebinds the module-level names (``catalogue_fc.H4_YEARS`` and the others listed in
``_BINDINGS``) to the profile's values, so the functions that read them at call time follow the profile.
``catalogue_fc`` imports ``EXCLUDED_WORDS`` from ``catalogue_n1`` by name; ``use`` rebinds both names.

This module imports no other module of the package at import time (the catalogues import it).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, fields, replace
from typing import Any

SIVA = "Siva"
READER_1 = "unrelated reader 1"


@dataclass(frozen=True)
class Profile:
    name: str                                   # the community's short name (stats for stats.stackexchange.com)
    archive: str                                # the archive file it was loaded from
    oracle_fingerprint: str | None              # the oracle this profile's values were derived on (None: not decided)
    # generator (catalogue_fc, catalogue_n1)
    h1_excluded_years: tuple | None             # years excluded from H1 as degenerate
    h1_fallback: tuple                          # H1 top-up pairs (short stratum, donor stratum); () = no top-up
    h4_years: tuple | None                      # the years of the fixed H4 set
    h4p_years: tuple                            # the off-grid H4 probe (H4P); () = not defined for the community
    h2_excluded: dict | None                    # word -> category, from the reading of the H2 sample
    h3_excluded: dict | None                    # word -> category, from the reading of the H3 sample
    n1_excluded_words: dict | None              # word -> category, from the reading of the D05E intermediate list
    word_sample_seed: int                       # seed of the reading samples of 200 words (H2, H3)
    # fresh set (fresh_set)
    fresh_seed: int
    fresh_counts: dict
    id_prefix: str
    rule_b: bool                                # exclusion rule (b): drop candidates used in the registered dev files
    dev_files: dict                             # the registered dev files (name -> sha256); used only with rule_b
    # oracle-check sample (oracle_sample)
    sample_seed: int
    sample_quotas: dict                         # shape -> (quota, checker)
    sample_h1: tuple                            # (over-cap questions from distinct years, within-cap questions)
    sample_n1_per_cell: int

    def undecided(self) -> list[str]:
        """The names of the values that are not yet decided (``None``)."""
        return [f.name for f in fields(self) if getattr(self, f.name) is None]

    @property
    def complete(self) -> bool:
        return not self.undecided()


STATS = Profile(
    name="stats",
    archive="stats.stackexchange.com.7z",
    oracle_fingerprint="5723274bb899b21a",
    # 2009 is excluded as degenerate (decision of 2026-11-16).
    h1_excluded_years=(2009,),
    h1_fallback=(),
    # A fixed set of 12 (decided 2026-11-16).
    h4_years=(2010, 2011, 2012, 2024),
    # The off-grid probe of H4 (decision 7 of 2026-11-26).
    h4p_years=(2011, 2024),
    # Fixed once from the reading of the seeded sample of 200 of the 1,613 eligible words (2026-11-26).
    h2_excluded={"multicolinearity": "misspelling"},
    # Fixed once from the reading of the seeded sample of 200 of the 9,397 eligible H3 words (seed 20261126).
    h3_excluded={"coeffcients": "misspelling", "seperately": "misspelling"},
    # Batch 102d: excluded from the intermediate cell of D05E after reading the whole eligible list (2026-11-26).
    n1_excluded_words={
        "jbowman": "site user name",
        "ttnphns": "site user name",
        "noredirect": "URL fragment",
        "aswell": "misspelling",
        "beacuse": "misspelling",
        "beeing": "misspelling",
        "wanna": "slang",
        "setosa": "data value (iris species)",
    },
    word_sample_seed=20261126,
    # Section 3 of v1.8; seed confirmed by Siva on 2026-11-30.
    fresh_seed=20261130,
    fresh_counts={"H1": 30, "H2": 30, "H3": 30, "H4": 12, "S1": 30, "S2": 30,
                  "D01E": 20, "D05E": 20, "D01": 50, "D05": 50, "D07": 25, "D04": 5},
    id_prefix="F-",
    rule_b=True,
    # Exclusion rule (b): every dev question file on Siva's machine, name -> sha256 (Batch 123b, from Siva's listing of
    # 2026-11-30: `find . -name 'questions_v2_dev*'` gave these 20 files, all in data/; `shasum -a 256`). Three pairs
    # have identical content (cp1 eligible and validated, cp1b eligible and validated, dev and dev.validated).
    dev_files={
        "questions_v2_dev_classD_cp1.eligible.jsonl":
            "9f0a0a0e1d831e114c34a01096410062c5fd178a1661aa21603fb05ae8ffaf3e",
        "questions_v2_dev_classD_cp1.jsonl":
            "e39ca29483d744f9fb02bf133fc69efeb8280974ea374736d55c923887b0cd25",
        "questions_v2_dev_classD_cp1.validated.jsonl":
            "9f0a0a0e1d831e114c34a01096410062c5fd178a1661aa21603fb05ae8ffaf3e",
        "questions_v2_dev_classD_cp1b.eligible.jsonl":
            "6532e3691bacd6565ca328534a671a90bd38d5fc19a99cec0f8aabb301f63d9d",
        "questions_v2_dev_classD_cp1b.final.alt.jsonl":
            "ae1aa88a10f0c7fa12f166a1d709e16868f06078a9917879742c714b9faad263",
        "questions_v2_dev_classD_cp1b.final.jsonl":
            "c8ea4653a49cf4ef0d8626073a92ad6f470085c22030bec9acf473218c6b284f",
        "questions_v2_dev_classD_cp1b.jsonl":
            "8b37a0428345876a03b0a0b6692a3b53e29d85fe2a9478120f6d38fe015b37b0",
        "questions_v2_dev_classD_cp1b.validated.jsonl":
            "6532e3691bacd6565ca328534a671a90bd38d5fc19a99cec0f8aabb301f63d9d",
        "questions_v2_dev_classD_n1probe.jsonl":
            "0b02b166d67e89ec6508c8ba8965a85267a8f444fefd3a100909bdb0b9178f81",
        "questions_v2_dev_classD_n1probe2.jsonl":
            "9bd5f25f32686ceabca4965548a61fdb384b13d41c653e016e816827e584f62d",
        "questions_v2_dev_classD_probe.jsonl":
            "206ce431f2d36f22914568484ee90ed50998a4f915c5665bcadf7d6fde320f2c",
        "questions_v2_dev_fc_probe_h1.jsonl":
            "4760f1b2128a0ccef3f80272dcba3e1a7fccfb01a5b5a0ee23c41ecc203d29c8",
        "questions_v2_dev_fc_probe_h2.jsonl":
            "b3c34564434430b46ca0c6b373e75926f65f183e3d340cef06a546a084853dd6",
        "questions_v2_dev_fc_probe_h3.jsonl":
            "800a6c2ea1630c163e0f88367c4eff1e940c3e751833c0551aa95a2066b71412",
        "questions_v2_dev_fc_probe_h3b.jsonl":
            "6abac834d9e0f2e147a92e39510ad82d13540589a0bf1c2ffa7bc27be466eedf",
        "questions_v2_dev_fc_probe_h3top.jsonl":
            "091f44ef50bf75ef08fc8af629611977fa0a76e75405f39af73c25283858ac11",
        "questions_v2_dev_fc_probe_h4p.jsonl":
            "17486c47b0c046bf8e389bf37b17ccdca48ef846f8e68b628f83726d4f342dc9",
        "questions_v2_dev_fc_probe_s.jsonl":
            "8e94c738440c6021657cca6a3e8582b52df432b503318c4c35baa5b45d0aa967",
        "questions_v2_dev.jsonl":
            "8629b0ed935186aa5c2a2f9963eeab87269d87661e8a28926fbd8e815787578c",
        "questions_v2_dev.validated.jsonl":
            "8629b0ed935186aa5c2a2f9963eeab87269d87661e8a28926fbd8e815787578c",
    },
    # Batch 106: seed fixed before generation; 78 questions (section 3 of v1.8).
    sample_seed=20261128,
    sample_quotas={"H1": (8, READER_1), "H2": (8, READER_1), "H3": (8, READER_1), "H4": (8, READER_1),
                   "S1": (8, SIVA), "S2": (8, SIVA),
                   "N1": (10, SIVA),
                   "D01": (5, SIVA), "D05": (5, SIVA), "D07": (5, SIVA), "D04": (5, SIVA)},
    sample_h1=(5, 3),
    sample_n1_per_cell=5,
)

# Candidate 1 of the extension (session log 17.94). Values fixed by v0.2 are set; values derived from the data by the
# rules of v0.2 section 5 were filled as they were decided and recorded (session log 17.106 to 17.110); the profile
# is complete.
ELECTRONICS = Profile(
    name="electronics",
    archive="electronics.stackexchange.com.7z",
    # Oracle data/oracle_electronics.sqlite, built 2026-12-15 from the archive (E-1 and E-2 passed; log 17.104).
    oracle_fingerprint="929b25492b92940d",
    # Section 5 rule (fewer than 10 questions): no year qualifies (2009 has 259 questions); x1_section5_years.py
    # (sha256 dc7a70e7...), log 17.106.
    h1_excluded_years=(),
    h1_fallback=(("over-cap", "within-cap"),),  # section 5: an over-cap shortfall is filled from within-cap years
    # Section 5 rule: usable years 2009, 2010, 2011, 2012, 2024 (at most H questions, at least 40 askers); four
    # drawn with random.Random(20261214).sample (2009, 2011, 2010, 2024), listed ascending as in study 1 (Siva's
    # decision of 2026-12-15); log 17.105, 17.106.
    h4_years=(2009, 2010, 2011, 2024),
    h4p_years=(),                               # the H4P probe is not part of the extension
    # Siva's reading of the seeded sample of 200 of the 806 eligible words (seed 20261214), 2026-12-16: none.
    h2_excluded={},
    # Siva's reading of the seeded sample of 200 of the 12,071 eligible words (seed 20261214, drawn with the N1 list
    # applied), 2026-12-16; study 1's categories only; log 17.110.
    h3_excluded={
        "amplfier": "misspelling",
        "aprox": "misspelling",
        "conected": "misspelling",
        "equivelant": "misspelling",
        "speced": "misspelling",
    },
    # Siva's reading of the whole eligible list of the D05E intermediate cell (116 words), 2026-12-16; study 1's
    # categories only (v0.2 section 5); log 17.107.
    n1_excluded_words={
        "apreciate": "misspelling",
        "apreciated": "misspelling",
        "aswell": "misspelling",
        "beeing": "misspelling",
        "begginer": "misspelling",
        "beleive": "misspelling",
        "sould": "misspelling",
        "tryed": "misspelling",
        "brhans": "site user name",
        "gclid": "URL fragment",
        "szlcsc": "URL fragment",
        "webdocs": "URL fragment",
        "wwwproducts": "URL fragment",
        "symlink": "URL fragment",
        "gonna": "slang",
    },
    word_sample_seed=20261214,                  # section 5
    fresh_seed=20261214,                        # section 6
    fresh_counts={"H1": 30, "H2": 30, "H3": 30, "H4": 12, "S1": 30, "S2": 30, "D01E": 20, "D05E": 20},
    id_prefix="X-",                             # section 6
    rule_b=False,                               # section 6: no dev candidate of the community exists
    dev_files={},
    sample_seed=20261215,                       # section 6: 28 questions, 4 per first-contact shape, 4 from N1
    sample_quotas={"H1": (4, SIVA), "H2": (4, SIVA), "H3": (4, SIVA), "H4": (4, SIVA),
                   "S1": (4, SIVA), "S2": (4, SIVA),
                   "N1": (4, SIVA)},
    sample_h1=(2, 2),                           # section 6: two over-cap from two years, two within-cap
    sample_n1_per_cell=2,                       # one per cell: (final, intermediate) x (D01E, D05E)
)

PROFILES: dict[str, Profile] = {p.name: p for p in (STATS, ELECTRONICS)}
DEFAULT = "stats"

_active: Profile = STATS


def get(name: str) -> Profile:
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"unknown community profile {name!r}; known: {sorted(PROFILES)}") from None


def active() -> Profile:
    return _active


def _empty_if_none(v: Any, empty: Any) -> Any:
    return empty if v is None else v


# (module, attribute, how the value is made from the profile). Lists and dicts are copied, so that changing a
# module's value (as some tests do) never changes the profile.
_BINDINGS: tuple[tuple[str, str, Any], ...] = (
    ("catalogue_fc", "H1_EXCLUDED_YEARS", lambda p: tuple(_empty_if_none(p.h1_excluded_years, ()))),
    ("catalogue_fc", "H4_YEARS", lambda p: tuple(_empty_if_none(p.h4_years, ()))),
    ("catalogue_fc", "H4P_YEARS", lambda p: tuple(p.h4p_years)),
    ("catalogue_fc", "H2_EXCLUDED", lambda p: dict(_empty_if_none(p.h2_excluded, {}))),
    ("catalogue_fc", "H3_EXCLUDED", lambda p: dict(_empty_if_none(p.h3_excluded, {}))),
    ("catalogue_fc", "EXCLUDED_WORDS", lambda p: dict(_empty_if_none(p.n1_excluded_words, {}))),
    ("catalogue_fc", "WORD_SAMPLE_SEED", lambda p: p.word_sample_seed),
    ("catalogue_n1", "EXCLUDED_WORDS", lambda p: dict(_empty_if_none(p.n1_excluded_words, {}))),
    ("fresh_set", "FRESH_SEED", lambda p: p.fresh_seed),
    ("fresh_set", "FRESH_COUNTS", lambda p: dict(p.fresh_counts)),
    ("fresh_set", "ID_PREFIX", lambda p: p.id_prefix),
    ("fresh_set", "RULE_B", lambda p: p.rule_b),
    ("fresh_set", "DEV_FILES", lambda p: dict(p.dev_files)),
    ("oracle_sample", "SEED", lambda p: p.sample_seed),
    ("oracle_sample", "QUOTAS", lambda p: dict(p.sample_quotas)),
    ("oracle_sample", "H1_OVER", lambda p: p.sample_h1[0]),
    ("oracle_sample", "H1_WITHIN", lambda p: p.sample_h1[1]),
    ("oracle_sample", "N1_PER_CELL", lambda p: p.sample_n1_per_cell),
    ("reading_sheet", "FRESH_PREFIX", lambda p: p.id_prefix),
    ("reading_sheet", "COMMUNITY", lambda p: p.name),
)


def bound_values(p: Profile) -> dict[tuple[str, str], Any]:
    """(module, attribute) -> the value ``use(p.name)`` binds."""
    return {(m, a): make(p) for m, a, make in _BINDINGS}


def _modules(m: str) -> list:
    """The module ``benchmark_v2.<m>``, and also ``__main__`` when that module is the one run with ``python -m``
    (it is then a second module object, whose globals its own functions read)."""
    import importlib

    out = [importlib.import_module(f"benchmark_v2.{m}")]
    main = sys.modules.get("__main__")
    if main is not None and getattr(getattr(main, "__spec__", None), "name", None) == f"benchmark_v2.{m}":
        out.append(main)
    return out


def use(name: str) -> Profile:
    """Make ``name`` the active profile: rebind the module-level values of the generator and its tools, and set the
    H1 template's top-up pairs. Returns the profile."""
    global _active
    p = get(name)
    for (m, a), v in bound_values(p).items():
        for mod in _modules(m):
            setattr(mod, a, v)
    for fc in _modules("catalogue_fc"):
        if fc.H1.fallback != p.h1_fallback:
            h1 = replace(fc.H1, fallback=p.h1_fallback)
            for i, t in enumerate(fc.TEMPLATES):      # the list itself is shared (pool_counts imports it)
                if t.id == "H1":
                    fc.TEMPLATES[i] = h1
            fc.H1 = h1
    _active = p
    return p


def add_argument(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--community", choices=sorted(PROFILES),
                    help=f"community profile (benchmark_v2.community); without it the active profile ({DEFAULT} "
                         f"unless changed), as at the tag")


def select(name: str | None) -> Profile:
    """``use(name)`` if a name is given, else the active profile unchanged."""
    return use(name) if name is not None else active()


def oracle_problem(p: Profile, fingerprint: str | None, explicit: bool) -> str | None:
    """Why the oracle (by fingerprint) may not be used with profile ``p``, or None. ``explicit``: the profile was
    named with ``--community``."""
    if fingerprint is None:
        return None
    if explicit:
        if p.oracle_fingerprint is not None and fingerprint != p.oracle_fingerprint:
            return (f"the oracle's fingerprint {fingerprint} is not the one registered for community profile "
                    f"{p.name} ({p.oracle_fingerprint})")
        return None
    owners = sorted(q.name for q in PROFILES.values() if q.oracle_fingerprint == fingerprint)
    if owners and p.name not in owners:
        return (f"this oracle (fingerprint {fingerprint}) is registered for community profile {owners[0]}; "
                f"name it with --community {owners[0]}")
    return None


def describe(p: Profile) -> str:
    """One line for a command's output: the profile, and what is still undecided."""
    line = f"community profile {p.name} ({p.archive})"
    if p.undecided():
        line += f"; INCOMPLETE, not yet decided: {', '.join(p.undecided())} (empty lists and years used)"
    return line
