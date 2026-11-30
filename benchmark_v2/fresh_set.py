"""Generate the pre-registered fresh question set (build item 11 of the pre-registration v1.8, Batch 123).

Run once, after the freeze tag ``cp1c-lite-freeze`` exists, on the oracle the supply was counted on. Everything that
decides which questions are drawn is a constant here, so that it is frozen by the tag:

- the counts per template (``FRESH_COUNTS``, section 3 of v1.8) and the seed (``FRESH_SEED``, 20261130, confirmed by
  Siva on 2026-11-30);
- the thresholds T and H of the generator (``FRESH_T``, ``FRESH_H``);
- exclusion rule (b) (decided 2026-11-18): every dev question file, registered by name and sha256 in ``DEV_FILES``
  (decision of 2026-11-30). The script reads exactly those files from ``--dev-dir``; it refuses if a registered file
  is missing or its sha256 differs, and refuses if the directory holds a dev question file
  (``questions_v2_dev*.jsonl``) that is not registered. A candidate whose exclusion key (``pool_counts.key``, the
  key the supply was counted with) appears in a dev file is dropped;
- the question ids carry the prefix ``F-`` (decision of 2026-11-30), so that no fresh id equals a dev id.

Candidates are the samplers' full lists, as in ``pool_counts``, so the draw comes from the pool whose supply was
counted; per template the generator report shows candidates, passing, excluded by rule (b) and the pool, which can
be compared with the recount of 2026-11-28. Selection is the generator's own (seeded order, quotas, caps).

There are no options for the seed, the counts, the templates or the thresholds: the command line takes the oracle,
the output file and the dev directory only. The output and its report (``<out>.report.txt``) are never
overwritten; the output may not be named like a dev file or a test file. The test split is never read.

Usage (after the tag):
    python -m benchmark_v2.fresh_set --oracle data/oracle_stats.sqlite --out data/questions_v2_fresh.jsonl
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import sys
from pathlib import Path

from benchmark_v2 import pool_counts, questions, union

FRESH_SEED = 20261130
FRESH_COUNTS: dict[str, int] = {"H1": 30, "H2": 30, "H3": 30, "H4": 12, "S1": 30, "S2": 30,
                                "D01E": 20, "D05E": 20, "D01": 50, "D05": 50, "D07": 25, "D04": 5}
FRESH_T = questions.T_INDEPENDENT
FRESH_H = questions.H_BENCH
ID_PREFIX = "F-"
DEV_GLOB = "questions_v2_dev*.jsonl"
# Exclusion rule (b): every dev question file on Siva's machine, name -> sha256 (Batch 123b, from Siva's listing of
# 2026-11-30: `find . -name 'questions_v2_dev*'` gave these 20 files, all in data/; `shasum -a 256`). Three pairs
# have identical content (cp1 eligible and validated, cp1b eligible and validated, dev and dev.validated).
DEV_FILES: dict[str, str] = {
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
}


class Refused(Exception):
    """A precondition of the fresh generation is not met; nothing is written."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_dev_files(dev_dir: Path, registered: dict[str, str]) -> list[tuple[str, str, int]]:
    """The registered dev files as (name, sha256, lines); refuses on an empty list, a missing file, a different
    sha256, a test-named file or an unregistered dev file in the directory."""
    if not registered:
        raise Refused("the registered list of dev files (DEV_FILES) is empty")
    named = pool_counts.refuse_test_names(sorted(registered))
    if named:
        raise Refused(f"a registered dev file is named like a test split: {named}")
    out = []
    for name, want in sorted(registered.items()):
        path = dev_dir / name
        if not path.is_file():
            raise Refused(f"registered dev file missing: {path}")
        got = sha256_file(path)
        if got != want:
            raise Refused(f"sha256 of {path} differs from the registered value: {got} (registered {want})")
        lines = sum(1 for line in path.read_text().splitlines() if line.strip())
        out.append((name, got, lines))
    on_disk = sorted(p.name for p in dev_dir.glob(DEV_GLOB) if p.is_file())
    unlisted = [n for n in on_disk if n not in registered]
    if unlisted:
        raise Refused(f"dev question files in {dev_dir} that are not registered: {unlisted}")
    return out


def templates_for(counts: dict[str, int]) -> list:
    by_id = {t.id: t for t in questions.all_templates()}
    unknown = sorted(set(counts) - set(by_id))
    if unknown:
        raise Refused(f"unknown templates: {unknown}")
    chosen = [by_id[k] for k in sorted(counts)]
    test = [t.id for t in chosen if t.split == "test"]
    if test:
        raise Refused(f"test-split templates are never generated here: {test}")
    return chosen


def check_out(out: Path) -> Path:
    """The report path for an output path; refuses an existing output or report and a dev- or test-like name."""
    report = out.with_name(out.name + ".report.txt")
    if fnmatch.fnmatch(out.name, DEV_GLOB):
        raise Refused(f"the output is named like a dev question file: {out.name}")
    if "test" in out.name.lower():
        raise Refused(f"the output is named like a test file: {out.name}")
    for p in (out, report):
        if p.exists():
            raise Refused(f"refusing to overwrite an existing file: {p}")
    return report


def generate(db, counts: dict[str, int], seed: int, excluded: dict[str, set], t_ind: int, h_cap: int,
             progress=None):
    """Records and reports of the fresh set (no file written)."""
    def exclude(tid: str, params: dict) -> bool:
        return pool_counts.key(tid, params) in excluded.get(tid, set())
    return questions.build_records(templates_for(counts), db, seed, dict(counts), t_ind, h_cap,
                                   progress=progress, exclude=exclude, id_prefix=ID_PREFIX, full=True)


def render(reports, counts: dict[str, int], seed: int, fingerprint: str, t_ind: int, h_cap: int,
           dev: list[tuple[str, str, int]], dev_notes: list[str], out: Path, out_sha: str, n_records: int) -> str:
    lines = ["Fresh-set generator report (benchmark_v2.fresh_set, build item 11, Batch 123)",
             f"generator {questions.GENERATOR_VERSION}; seed {seed}; oracle fingerprint {fingerprint}; "
             f"T {t_ind}; H {h_cap}; id prefix {ID_PREFIX}",
             "",
             "Exclusion rule (b): registered dev files (name, sha256, questions)"]
    lines += [f"  {n}  {s}  {k}" for n, s, k in dev]
    lines += [f"  note: {x}" for x in dev_notes if "OTHER ORACLE" in x]
    lines += ["", f"{'template':8s} {'asked':>5s} {'got':>4s} {'cand':>7s} {'passing':>8s} {'rule b':>7s} {'pool':>7s}"]
    for r in reports:
        lines.append(f"{r.template:8s} {counts[r.template]:5d} {r.accepted:4d} {r.candidates:7d} {r.passing:8d} "
                     f"{r.rejected.get(questions.EXCLUDED_RULE_B, 0):7d} {r.pool:7d}"
                     + ("   <-- SHORT" if r.accepted < counts[r.template] else ""))
    lines += ["", questions.render_report(reports, counts), ""]
    short = [r.template for r in reports if r.accepted < counts[r.template]]
    lines.append(f"{n_records} questions written to {out}; sha256 {out_sha}"
                 + (f"; SHORT: {short}" if short else "; no template short"))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--out", required=True, help="JSON lines output file (never overwritten)")
    ap.add_argument("--dev-dir", default="data", help="directory of the registered dev question files")
    args = ap.parse_args(argv)
    out = Path(args.out)
    try:
        report_path = check_out(out)
        dev = check_dev_files(Path(args.dev_dir), DEV_FILES)
        templates_for(FRESH_COUNTS)
        if not Path(args.oracle).is_file():
            raise Refused(f"oracle not found: {args.oracle}")
    except Refused as e:
        print(f"refused: {e}; nothing written", file=sys.stderr)
        return 2
    db = union.open_union(args.oracle)
    try:
        fingerprint = questions.oracle_fingerprint(db)
        try:
            excluded, dev_notes = pool_counts.excluded_keys([str(Path(args.dev_dir) / n) for n, _, _ in dev],
                                                            fingerprint)
        except pool_counts.SplitRefused as e:
            print(f"refused: {e}; nothing written", file=sys.stderr)
            return 2
        records, reports = generate(db, FRESH_COUNTS, FRESH_SEED, excluded, FRESH_T, FRESH_H,
                                    progress=lambda m: print(m, file=sys.stderr, flush=True))
    finally:
        db.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    text = render(reports, FRESH_COUNTS, FRESH_SEED, fingerprint, FRESH_T, FRESH_H, dev, dev_notes, out,
                  sha256_file(out), len(records))
    with open(report_path, "x") as f:
        f.write(text)
    print(text)
    print(f"report written to {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
