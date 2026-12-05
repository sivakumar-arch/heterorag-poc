"""P2 replays: build samples A and B2 from the OFF result files, and run the OFF and ON replays (build item 12 of
the pre-registration v1.8, Batch 124).

Two subcommands.

``plan`` (reads result files, question files and C6 replay reports; writes one samples file, never overwritten):
  sample A   every OFF-silent case (outcome ``wrong`` or ``partial_violated``), less the cases whose answer equals a
             stored alternative gold (``ambiguity.match``); adjudicated exclusions are applied by the scorer.
  sample B2  every OFF-correct case for which a check of S (C0, R1 to R5, R7) fires on ANY recorded draft of ANY step
             (the final query and every reply recorded in ``translation_raw``, read through the translator's own
             ``clean_reply``), or the C5 counter is above zero on a step in the C5 scope, or C6 fired on the row in a
             ``c6_replay`` report (section 4 of v1.8, the skip rule).
  Each A case carries its pattern key (``pattern_key``); each B2 case carries every firing and its key
  (shape, step, check): the first step in plan order with a firing and, on it, the first check in the fixed order
  C0, R1, R2, R3, R4, R5, R7, C5, C6; a case that only C6 flags has the step "-" (decision 1 of 2026-12-05).
  K per OFF file (decision A of 2026-11-30): 1 if the translator is a local model run at temperature 0
  (``ollama_sampling`` "zero"), 3 otherwise (default sampling, hosted). The replay setup (models, sampling, thinking,
  cap, bind policy, question file) is copied from the OFF file's metadata. Refused: an OFF file run with the
  semantic checks on, with a reply bonus (the Gemma thinking-on run, outside every rule), incomplete, or without
  the metadata the setup needs; a file without a C6 report, unless ``--no-c6`` (then the samples are marked and
  are not the registered samples). ``--max-cases N`` keeps the first N cases of each sample per file (by question
  id), for a smoke run only; such samples are marked ``limited``. Rows that repaired a translation but carry no
  recorded drafts are counted per file (the draft rule sees only their final queries). The plan prints, per OFF file, the cases, the replays, the expected
  translator calls and the expected hours, from the file's recorded mean per question (planning time removed,
  because a replay is given the plan).

``run`` (calls the models and the stores, through ``run_slice --plan-from --ids``): one output per
  (OFF file, arm, repeat), named ``<out-dir>/<OFF stem>.<arm>.k<i>.json``. A complete output is skipped, an incomplete
  one is continued with ``--resume``, a missing one is started; nothing is ever overwritten. ``--file`` or ``--rung``
  restricts the run to one OFF file or one rung (overnight blocks). After each output is complete, its
  infrastructure failures (``INFRA_MARKERS``: API or network failures, timeouts, rate limits, store connection
  errors, crashes) are run again, up to ``MAX_RERUNS`` times, into ``<stem>.rerun<j>.json``; every rerun is listed in
  ``<out-dir>/reruns.json``. A failure that persists is scored as "other" (``p2_score``). run_slice prints one progress
  line per case; the driver prints one line per replay output.

    python -m benchmark_v2.p2_replay plan data/t0_gptoss_cost_1.json --c6 data/c6_replay_t0.json \\
        --out-dir data/p2_wave1
    python -m benchmark_v2.p2_replay run --samples data/p2_wave1/samples.json --rung ollama:gpt-oss:20b@zero
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from benchmark_v2 import dev_pass, pattern_key, resume
from benchmark_v2.replay_checks import outcome_class
from heterorag.federation.semantic_checks import Signatures, candidate_errors
from heterorag.federation.translator import clean_reply

ORDER = ("C0", "R1", "R2", "R3", "R4", "R5", "R7", "C5", "C6")       # fixed order of the B2 key (decision 1)
S_CHECKS = ("R1", "R2", "R3", "R4", "R5", "R7")
MAX_RERUNS = 2                                                        # addition A of 2026-12-05
INFRA_MARKERS = tuple(sorted(resume._NAMES | {"OperationalError", "ServiceUnavailable", "SessionExpired",
                                               "TransportError", "ConnectionTimeout", "InterfaceError"}))
ARMS = ("off", "on")
SAMPLES_NAME = "samples.json"
CONTROLLED_ENV = ("HETERORAG_PLANNER_MODEL", "HETERORAG_TRANSLATOR_MODEL", "HETERORAG_OLLAMA_SAMPLING",
                  "HETERORAG_OLLAMA_THINK", "HETERORAG_REPLY_BONUS", "HETERORAG_SEMANTIC_CHECKS")


class Refused(Exception):
    """A precondition is not met; nothing is written."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_result(path: str) -> dict:
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------------------- the OFF files

def setup_of(name: str, meta: dict) -> dict:
    """Replay setup copied from an OFF file's metadata; refuses a file that cannot be an OFF file of a registered run."""
    if meta.get("semantic_checks"):
        raise Refused(f"{name}: run with the semantic checks on; only OFF runs are replayed")
    if str(meta.get("reply_bonus") or "0") != "0":
        raise Refused(f"{name}: reply bonus {meta.get('reply_bonus')} (a run outside every rule)")
    if meta.get("complete") is False:
        raise Refused(f"{name}: the run is incomplete")
    missing = [k for k in ("translator_model", "planner_model", "questions_file", "cap", "bind_policy") if not meta.get(k)]
    if missing:
        raise Refused(f"{name}: metadata lacks {missing}")
    model = str(meta["translator_model"])
    sampling = str(meta.get("ollama_sampling") or "model")
    local = model.startswith("ollama:")
    k = 1 if (local and sampling == "zero") else 3
    return {"translator_model": model, "planner_model": str(meta["planner_model"]), "ollama_sampling": sampling,
            "ollama_think": meta.get("ollama_think"), "cap": int(meta["cap"]), "bind_policy": meta["bind_policy"],
            "questions_file": meta["questions_file"], "K": k, "hosted": not local,
            "rung": f"{model}@{sampling if local else 'model'}", "providers": meta.get("providers")}


def replay_env(setup: dict, arm: str, base: dict | None = None) -> dict:
    """The environment of one replay: the inherited environment with the controlled variables set from the setup."""
    env = dict(os.environ if base is None else base)
    for k in CONTROLLED_ENV:
        env.pop(k, None)
    env["HETERORAG_PLANNER_MODEL"] = setup["planner_model"]
    env["HETERORAG_TRANSLATOR_MODEL"] = setup["translator_model"]
    if setup["ollama_sampling"] == "zero":
        env["HETERORAG_OLLAMA_SAMPLING"] = "zero"
    if setup.get("ollama_think") not in (None, ""):
        env["HETERORAG_OLLAMA_THINK"] = str(setup["ollama_think"])
    if arm == "on":
        env["HETERORAG_SEMANTIC_CHECKS"] = "1"
    return env


# ----------------------------------------------------------------------------- the skip rule

def firings(row: dict, sigs: Signatures, c6_status: str | None) -> list[dict]:
    """Every firing of F on a row: S on the final query and on every recorded draft of every step, C5 on the step
    records, C6 from the replay report. Each firing is (step, check, where)."""
    out: list[dict] = []
    plan = dev_pass._with_origins(dev_pass._plan(row), dev_pass.bind_origins(row))
    queries = row.get("queries") or {}
    raw = row.get("translation_raw") or {}
    if plan is not None:
        for st in plan.steps:
            texts = []
            if queries.get(st.id):
                texts.append(("final", str(queries[st.id])))
            texts += [(f"draft {i}", clean_reply(r)) for i, r in enumerate(raw.get(st.id) or [], 1)]
            for where, text in texts:
                if not text:
                    continue
                found = candidate_errors(st, text, sigs)
                for c in S_CHECKS:
                    if found[c]:
                        out.append({"step": st.id, "check": c, "where": where})
                if dev_pass.c0_fires(st, text):
                    out.append({"step": st.id, "check": "C0", "where": where})
        recs = row.get("step_records") or []
        scoped = {st.id for st in plan.steps if st.bind is not None and dev_pass.in_scope(st, "narrow")}
        for r in recs:
            if r.get("step") in scoped and (r.get("outside_bound") or 0) > 0:
                out.append({"step": r["step"], "check": "C5", "where": "step record"})
    if dev_pass.C6_STATUS.get(c6_status):
        out.append({"step": "-", "check": "C6", "where": "c6 replay"})
    return out


def b2_key(row: dict, fs: list[dict]) -> tuple[str, str, str]:
    """(shape, step, check): the first step in plan order with a firing, the first check on it in ORDER."""
    plan = dev_pass._plan(row)
    order = [st.id for st in plan.steps] if plan is not None else []
    stepped = [f for f in fs if f["step"] != "-"]
    if stepped:
        first = min(stepped, key=lambda f: order.index(f["step"]) if f["step"] in order else len(order))["step"]
        checks = {f["check"] for f in stepped if f["step"] == first}
        return (row["template"], first, next(c for c in ORDER if c in checks))
    return (row["template"], "-", "C6")


# ----------------------------------------------------------------------------- plan

def mean_replay_seconds(rows: list[dict]) -> float:
    vals = [max(0.0, float(r.get("total_s") or 0.0) - float((r.get("phase_ms") or {}).get("plan", 0.0)) / 1000.0)
            for r in rows if not r.get("infra")]
    return sum(vals) / len(vals) if vals else 0.0


def mean_translator_calls(rows: list[dict]) -> float:
    vals = [int(((r.get("usage") or {}).get("translator") or {}).get("calls") or 0) for r in rows if not r.get("infra")]
    return sum(vals) / len(vals) if vals else 0.0


def build_plan(off_paths: list[str], c6_reports: list[str], no_c6: bool, out_dir: Path,
               max_cases: int | None = None) -> dict:
    c6: dict[str, dict[str, str]] = {}
    for p in c6_reports:
        try:
            c6.update(dev_pass._load_c6(p))
        except ValueError as e:
            raise Refused(str(e))
    sigs = Signatures.poc()
    files, cases, replays = {}, [], []
    names = [Path(p).name for p in off_paths]
    if len(set(names)) != len(names):
        raise Refused("two OFF files share a name")
    for path in off_paths:
        name = Path(path).name
        res = load_result(path)
        setup = setup_of(name, res.get("meta") or {})
        if name not in c6 and not no_c6:
            raise Refused(f"{name}: no C6 replay report given (use --c6, or --no-c6 for a run that is not registered)")
        qrecs = pattern_key.load_questions(setup["questions_file"])
        if any(r.get("split") == "test" for r in qrecs.values()):
            raise Refused(f"{setup['questions_file']}: holds a test-split record")
        rows = res["rows"]
        a, b2 = [], []
        for row in rows:
            qid, rec = row["question_id"], qrecs.get(row["question_id"])
            cls = dev_pass.row_class(row, rec)
            if cls == "silent":
                a.append({"off_file": name, "question_id": qid, "sample": "A", "template": row["template"],
                          "stratum": dev_pass.base_stratum(rec), "key": list(pattern_key.pattern_key(row, rec))})
            elif cls in ("correct_ne", "correct_e"):
                fs = firings(row, sigs, (c6.get(name) or {}).get(qid))
                if fs:
                    b2.append({"off_file": name, "question_id": qid, "sample": "B2", "template": row["template"],
                               "stratum": dev_pass.base_stratum(rec), "key": list(b2_key(row, fs)), "firings": fs})
        a, b2 = sorted(a, key=lambda c: c["question_id"]), sorted(b2, key=lambda c: c["question_id"])
        chosen = (a + b2) if max_cases is None else (a[:max_cases] + b2[:max_cases])
        cases += chosen
        ids = [c["question_id"] for c in chosen]
        stem = Path(name).stem
        for arm in ARMS:
            for k in range(1, setup["K"] + 1):
                if ids:
                    replays.append({"off_file": name, "rung": setup["rung"], "arm": arm, "k": k, "ids": ids,
                                    "out": str(out_dir / f"{stem}.{arm}.k{k}.json")})
        n_out = len(ids) * setup["K"] * 2
        files[name] = {"path": str(path), "sha256": sha256_file(Path(path)), "setup": setup,
                       "rows": len(rows), "n_correct": sum(1 for r in rows if outcome_class(r) == "correct"),
                       "n_A": sum(1 for c in chosen if c["sample"] == "A"),
                       "n_B2": sum(1 for c in chosen if c["sample"] == "B2"),
                       "replays_of_cases": n_out,
                       # rows that repaired a translation but carry no recorded drafts: the draft rule cannot see them
                       "repaired_rows_without_drafts": sum(1 for r in rows if (r.get("translation_repairs") or 0) > 0
                                                           and not r.get("translation_raw")),
                       "expected_translator_calls": round(n_out * mean_translator_calls(rows)),
                       "expected_hours": round(n_out * mean_replay_seconds(rows) / 3600.0, 2)}
    return {"version": 1, "c6_missing": bool(no_c6), "limited": max_cases is not None, "max_cases": max_cases,
            "max_reruns": MAX_RERUNS, "files": files, "cases": cases, "replays": replays}


def render_plan(s: dict) -> str:
    lines = [f"{'OFF file':34s} {'rung':34s} {'K':>2s} {'A':>4s} {'B2':>4s} {'replays':>8s} {'calls':>7s} {'hours':>6s}"]
    tot = defaultdict(float)
    for name, f in s["files"].items():
        st = f["setup"]
        lines.append(f"{name:34s} {st['rung']:34s} {st['K']:2d} {f['n_A']:4d} {f['n_B2']:4d} {f['replays_of_cases']:8d} "
                     f"{f['expected_translator_calls']:7d} {f['expected_hours']:6.2f}" + ("  (hosted: API time)" if st["hosted"] else ""))
        for k in ("n_A", "n_B2", "replays_of_cases", "expected_translator_calls", "expected_hours"):
            tot[k] += f[k]
    lines.append(f"{'total':34s} {'':34s} {'':2s} {int(tot['n_A']):4d} {int(tot['n_B2']):4d} {int(tot['replays_of_cases']):8d} "
                 f"{int(tot['expected_translator_calls']):7d} {tot['expected_hours']:6.2f}")
    lines.append("hours: replays of cases x the file's mean seconds per question, planning time removed (a replay is given "
                 "the plan); calls: the file's mean translator calls per question")
    if s["c6_missing"]:
        lines.append("NOTE: built with --no-c6: B2 lacks the C6 firings; these are not the registered samples")
    for name, f in s["files"].items():
        if f["repaired_rows_without_drafts"]:
            lines.append(f"NOTE: {name}: {f['repaired_rows_without_drafts']} row(s) repaired a translation but carry no "
                         f"recorded drafts; the draft rule sees only their final queries")
    if s["limited"]:
        lines.append(f"NOTE: limited to {s['max_cases']} case(s) of each sample per file (smoke run); not the registered samples")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- run

def is_infra(row: dict) -> bool:
    if row.get("infra"):
        return True
    if str(row.get("reason") or "").startswith("crash:"):
        return True
    text = " ".join(str(e) for e in (row.get("step_errors") or []))
    return any(m in text for m in INFRA_MARKERS)


def output_state(path: Path) -> str:
    """missing | incomplete | complete."""
    if not path.exists():
        return "missing"
    try:
        meta = load_result(str(path)).get("meta") or {}
    except (json.JSONDecodeError, OSError):
        return "incomplete"
    return "complete" if meta.get("complete") else "incomplete"


def run_slice_argv(setup: dict, off_path: str, ids: list[str], out: Path, resume_it: bool) -> list[str]:
    argv = [sys.executable, "-m", "benchmark_v2.run_slice", "--questions", setup["questions_file"],
            "--plan-from", off_path, "--ids", ",".join(ids), "--out", str(out),
            "--cap", str(setup["cap"]), "--bind-policy", str(setup["bind_policy"])]
    return argv + (["--resume"] if resume_it else [])


def _run_to_complete(argv_of, env: dict, out: Path, runner, say) -> int:
    """Run one output to completion: start it, or continue it. Never called on a complete output."""
    state = output_state(out)
    if state == "complete":
        return 0
    rc = runner(argv_of(state == "incomplete"), env)
    if rc != 0:
        say(f"  run_slice exited {rc} for {out}; nothing is overwritten: start the same command again to resume")
    return rc


def run(samples: dict, only_file: str | None = None, only_rung: str | None = None, runner=None, say=print,
        out_dir: Path | None = None) -> int:
    runner = runner or (lambda argv, env: subprocess.run(argv, env=env).returncode)
    files = samples["files"]
    todo = [r for r in samples["replays"]
            if (only_file is None or r["off_file"] == only_file) and (only_rung is None or r["rung"] == only_rung)]
    if not todo:
        say("no replay selected")
        return 2
    log_path = (out_dir or Path(todo[0]["out"]).parent) / "reruns.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    for i, rep in enumerate(todo, 1):
        f = files[rep["off_file"]]
        setup, out = f["setup"], Path(rep["out"])
        env = replay_env(setup, rep["arm"])
        say(f"[{i}/{len(todo)}] {rep['off_file']} {rep['arm'].upper()} k{rep['k']}: {len(rep['ids'])} cases -> {out} "
            f"({output_state(out)})")
        out.parent.mkdir(parents=True, exist_ok=True)
        rc = _run_to_complete(lambda r, _o=out: run_slice_argv(setup, f["path"], rep["ids"], _o, r), env, out, runner, say)
        if rc != 0:
            return rc
        prev = out
        for j in range(1, MAX_RERUNS + 1):
            bad = [r["question_id"] for r in load_result(str(prev))["rows"] if is_infra(r)]
            if not bad:
                break
            nxt = out.with_name(f"{out.stem}.rerun{j}.json")
            say(f"  rerun {j} of {MAX_RERUNS}: {len(bad)} infrastructure failure(s) {bad} -> {nxt}")
            entry = {"replay": str(out), "rerun": j, "ids": bad, "out": str(nxt)}
            if entry not in log:
                log.append(entry)
                log_path.write_text(json.dumps(log, indent=1))
            rc = _run_to_complete(lambda r, _n=nxt: run_slice_argv(setup, f["path"], bad, _n, r), env, nxt, runner, say)
            if rc != 0:
                return rc
            prev = nxt
    say("all selected replays complete")
    return 0


# ----------------------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="build samples A and B2 and the replay list (writes one samples file)")
    p.add_argument("off_files", nargs="+")
    p.add_argument("--c6", action="append", default=[], help="c6_replay report with per-row status (repeatable)")
    p.add_argument("--no-c6", action="store_true", help="build without C6 firings (not the registered samples)")
    p.add_argument("--out-dir", required=True, help="directory of the samples file and the replay outputs")
    p.add_argument("--max-cases", type=int, help="keep the first N cases of each sample per OFF file (smoke run only)")
    r = sub.add_parser("run", help="run the replays of a samples file (calls the models and the stores)")
    r.add_argument("--samples", required=True)
    g = r.add_mutually_exclusive_group()
    g.add_argument("--file", help="only the replays of this OFF file (its file name)")
    g.add_argument("--rung", help="only the replays of this rung (as printed by plan)")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "plan":
            out_dir = Path(args.out_dir)
            target = out_dir / SAMPLES_NAME
            if target.exists():
                raise Refused(f"refusing to overwrite an existing samples file: {target}")
            if "questions_v2_dev" in out_dir.name or "test" in out_dir.name.lower():
                raise Refused(f"the output directory is named like a dev question file or a test file: {out_dir}")
            s = build_plan(args.off_files, args.c6, args.no_c6, out_dir, args.max_cases)
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(target, "x") as fh:
                fh.write(json.dumps(s, indent=1))
            print(render_plan(s))
            print(f"samples written to {target}")
            return 0
        samples = json.loads(Path(args.samples).read_text())
        for name, f in samples["files"].items():
            if sha256_file(Path(f["path"])) != f["sha256"]:
                raise Refused(f"{name}: the OFF file changed since the samples were built")
        return run(samples, args.file, args.rung, out_dir=Path(args.samples).parent)
    except Refused as e:
        print(f"refused: {e}; nothing written", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
