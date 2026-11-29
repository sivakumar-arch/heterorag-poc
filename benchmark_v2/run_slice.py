"""
benchmark_v2/run_slice.py
=========================
Vertical slice (Interface Specification v2.1, section 12): run the model-driven pipeline
(planner, translator, executor) on validated benchmark questions against the live stores and
score every stage separately, so that a failure is attributed to a stage.

Per question:

* ``plan_valid``      the planner returned a plan that passes the plan validator;
* ``plan_equal``      the plan has the same structure as the annotated plan (operators, stores,
                      modes, entity types, kinds, k, dependencies; step names and sub-question
                      wording are ignored);
* ``translation_ok``  every retrieve step produced a query that passed the static checks;
* ``outcome``         correct, wrong, partial_valid, partial_violated, abstain_expected or
                      abstain_unexpected (spec section 7);
* cost: model calls, tokens and seconds per role, repairs, rows read, native calls, wall time.

Models are selected per role with HETERORAG_PLANNER_MODEL and HETERORAG_TRANSLATOR_MODEL
(default claude-haiku-4-5-20251001, decision D23). Use only questions that passed
``validate_instances``; questions of the test split are scored but never printed with gold.

    python -m benchmark_v2.run_slice --questions data/questions_v2_dev.validated.jsonl \
        --templates S09,P01,P02 --limit 6 --out data/slice_dev.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmark_v2 import resume
from heterorag.federation import Executor, Plan, PlanError
from heterorag.federation.bindplan import BindPolicy
from heterorag.federation.guarantee import Guarantee, holds
from heterorag.federation.llm_config import semantic_checks_enabled
from heterorag.federation.plan import Op

CAP = 10_000           # hard cap H of the benchmark (decision D25); the instance validator uses a larger one


# ----------------------------------------------------------------------------- plan equality

def signature(plan: Plan) -> tuple:
    """Structure of the plan below its final step. Names and sub-question wording are ignored;
    inputs of intersect and union are unordered, inputs of subtract are ordered."""
    by = plan.by_id()
    memo: dict[str, tuple] = {}

    def sig(sid: str) -> tuple:
        if sid in memo:
            return memo[sid]
        s = by[sid]
        ins = tuple(sig(i) for i in s.inputs)
        if s.op in (Op.INTERSECT, Op.UNION):
            ins = tuple(sorted(ins, key=repr))
        bind = (s.bind.entity,) if s.bind else ()
        memo[sid] = (s.op.value, s.store.value if s.store else None, s.mode.value if s.mode else None,
                     s.output, s.kind.value, s.k, bind, ins)
        return memo[sid]

    return sig(plan.sink().id)


def plans_equal(a: Plan | None, b: Plan) -> bool:
    return a is not None and signature(a) == signature(b)


# ----------------------------------------------------------------------------- outcome

def _value(ans, answer_type: str):
    return list(ans.value) if answer_type == "ranked" else (set(ans.value) if answer_type == "ids" else ans.value)


def thinking_meta(rows: list[dict], ollama_think: str | None) -> dict:
    """Batch 117: how many model calls of the run returned reasoning text, and how much (characters), with the
    leak mark: thinking was set off (``HETERORAG_OLLAMA_THINK=false``) and a call still returned reasoning text.
    A leak is recorded and reported; the run is kept, never repeated and no setting is changed because of it (Siva,
    2026-11-29). Rows of files made before this batch carry no counts; ``thinking_recorded`` says so. The figures
    cover the Ollama provider (reasoning text); hosted providers report thinking as tokens (``thinking_tokens``)."""
    calls = sum(int(r.get("llm_calls") or 0) for r in rows)
    think = sum(int(r.get("thinking_calls") or 0) for r in rows)
    return {"llm_calls": calls, "thinking_calls": think,
            "thinking_chars": sum(int(r.get("thinking_chars") or 0) for r in rows),
            # a crash row keeps no usage of the calls made before the crash (as for tokens), so it is not counted
            "thinking_recorded": all("thinking_calls" in r for r in rows if not str(r.get("reason") or "").startswith("crash:")),
            "thinking_off_leak": str(ollama_think).lower() == "false" and think > 0}


def thinking_line(m: dict) -> str:
    """The setup-table figure: thinking off (no reasoning text) on X of Y calls."""
    line = (f"thinking: off on {m['llm_calls'] - m['thinking_calls']} of {m['llm_calls']} model calls; "
            f"{m['thinking_calls']} returned reasoning text ({m['thinking_chars']} characters)")
    if m["thinking_off_leak"]:
        line += ("\nWARNING: thinking was set off but some calls returned reasoning text. The run is kept and the "
                 "leak is reported (no rerun, no setting change).")
    return line


def classify(answer, rec: dict) -> str:
    """Outcome of one question (spec section 7). Class N (expected abstention) is not built yet,
    so every abstention is unexpected unless the record says otherwise."""
    if answer.abstained:
        return "abstain_expected" if rec.get("expect_abstain") else "abstain_unexpected"
    at, gold = rec["answer_type"], rec["gold"]
    truth = list(gold) if at == "ranked" else (set(gold) if at == "ids" else gold)
    got = _value(answer, at)
    if answer.guarantee is Guarantee.EXACT:
        return "correct" if got == truth else "wrong"
    return "partial_valid" if holds(answer.guarantee, got, truth) else "partial_violated"


def answer_scores(answer, rec: dict) -> dict:
    """Set-level precision, recall and F1 of a returned id set against the gold set, the same
    definition as the agent baseline. Empty for an abstention and for a scalar answer."""
    if answer.abstained or rec["answer_type"] == "scalar":
        return {"precision": None, "recall": None, "f1": None}
    got = {str(x).strip() for x in answer.value}
    want = {str(x).strip() for x in rec["gold"]}
    if not got and not want:            # N1: an empty answer to a question whose true answer is empty
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    tp = len(got & want)
    p = tp / len(got) if got else 0.0
    r = tp / len(want) if want else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


# ----------------------------------------------------------------------------- one question

def answer_digest(answer) -> dict:
    """The answer in a form that can be compared between runs without storing a long list: type, size, a hash of
    the items (sorted for sets, in order for a ranked list) and the first 20 items. A scalar keeps its value."""
    v = answer.value
    if answer.type == "abstain" or v is None:
        return {"type": "abstain", "reason": answer.reason}
    if answer.type == "scalar":
        return {"type": "scalar", "value": v}
    items = list(v) if answer.type == "ranked" else sorted(v, key=str)
    return {"type": answer.type, "size": len(items),
            "sha1": hashlib.sha1(json.dumps(items, default=str).encode()).hexdigest(), "head": items[:20]}


def load_replay_plans(path: str) -> dict[str, Plan]:
    """question id -> the plan recorded in a result file (rows without a plan are left out). The plan is stored
    as the dict written by ``Plan.to_dict``; a bare list of steps is accepted as well."""
    out: dict[str, Plan] = {}
    for r in json.loads(Path(path).read_text())["rows"]:
        d = r.get("plan")
        if d:
            out[r["question_id"]] = Plan.from_dict(d if isinstance(d, dict) else {"steps": d})
    return out


def c6_counts(translations) -> dict:
    """Batch 107: C6 probes, firings and skips per store over every translation of the row (replaced ones included,
    since their probes were run), with the skip reasons."""
    out: dict = {}
    for t in translations:
        n = getattr(t, "c6_probes", 0)
        if not n:
            continue
        d = out.setdefault(getattr(t, "store", "") or "?", {"probes": 0, "fired": 0, "skipped": 0, "skip_reasons": []})
        d["probes"] += n
        d["fired"] += getattr(t, "c6_fired", 0)
        d["skipped"] += getattr(t, "c6_skipped", 0)
        d["skip_reasons"] += list(getattr(t, "c6_skip_reasons", []))
    return out


def c6_totals(rows: list[dict]) -> dict:
    """Batch 107: C6 counts per store over the rows of a run (the run is one model, so this is per store and model)."""
    out: dict = {}
    for r in rows:
        for store, d in (r.get("c6") or {}).items():
            t = out.setdefault(store, {"probes": 0, "fired": 0, "skipped": 0})
            for k in t:
                t[k] += d.get(k, 0)
    return out


def run_one(rec: dict, federation, plan: Plan | None = None) -> dict:
    t0 = time.perf_counter()
    out = federation.answer(rec["text"], plan=plan) if plan is not None else federation.answer(rec["text"])
    gold_plan = Plan.from_dict({"steps": rec["plan"]})
    totals = out.run.totals() if out.run else {}
    errors = {k: t.errors for k, t in out.translations.items() if t.errors}
    row = {
        "question_id": rec["question_id"], "template": rec["template"], "class": rec.get("class"),
        "split": rec["split"], "stratum": rec.get("stratum"), "text": rec["text"],
        "plan_valid": out.plan is not None,
        "plan_equal": plans_equal(out.plan, gold_plan),
        "plan_abstain": out.plan_result.abstain,
        "plan_errors": out.plan_result.errors,
        "plan_repairs": out.plan_result.repairs,
        "translation_ok": bool(out.translations) and not errors,
        "translation_errors": errors,
        "translation_attempt_errors": {k: t.attempt_errors for k, t in out.translations.items() if any(t.attempt_errors)},
        "translation_repairs": sum(max(0, t.attempts - 1) for t in out.translations.values()),
        "store_rejections": sum(t.store_rejections for t in out.translations.values()),
        "translation_notes": [n for t in out.translations.values() for n in t.notes],
        "outcome": classify(out.answer, rec),
        "answer_type": out.answer.type, "guarantee": out.answer.guarantee.value,
        "reason": out.answer.reason, **answer_scores(out.answer, rec),
        "plan": out.plan.to_dict() if out.plan else None,
        "queries": out.queries,
        "usage": {"planner": out.planner_usage.to_dict(), "translator": out.translator_usage.to_dict()},
        "limit_stops": out.planner_usage.limit_stops + out.translator_usage.limit_stops,     # Batch 116
        # Batch 117: model calls of the question and how many of them returned reasoning text, and how much
        "llm_calls": out.planner_usage.calls + out.translator_usage.calls,
        "thinking_calls": out.planner_usage.thinking_calls + out.translator_usage.thinking_calls,
        "thinking_chars": out.planner_usage.thinking_chars + out.translator_usage.thinking_chars,
        "rows_read": int(totals.get("rows_read", 0)), "native_calls": int(totals.get("calls", 0)),
        "store_ms": round(float(totals.get("wall_ms", 0.0)), 1),
        # Batch 91: volume moved, the hard cap, and where the time went. Result files made before this batch hold
        # bytes 0 in every step record (the store clients never reported it), so they cannot be used for volumes.
        "bytes_in": int(totals.get("bytes", 0)), "bytes_out": int(totals.get("bytes_out", 0)),
        "h_hit": bool(totals.get("cap_hits", 0)),
        "h_hit_steps": [r.step_id for r in out.run.records.values() if r.cap_hit] if out.run else [],
        "phase_ms": {k: round(v, 1) for k, v in out.phase_ms.items()},
        "total_s": round(time.perf_counter() - t0, 2),
        "step_errors": [r.error for r in out.run.records.values() if r.error] if out.run else [],
        "bind_policy": out.bind_policy,
        "bind_decisions": [d.to_dict() for d in out.bind_decisions],
        "bind_fallbacks": out.bind_fallbacks,
        "estimates": {k: ({"n": e.n, "basis": e.basis, "why": e.why} if e.why else {"n": e.n, "basis": e.basis})
                      for k, e in out.estimates.items()},
        "probe_ms": round(out.probe_ms, 1),
        "executed_plan": out.executed_plan.to_dict() if out.executed_plan else None,
        "semantic_checks": semantic_checks_enabled(),
        "c6": c6_counts(list(out.translations.values()) + list(out.discarded)),
        "plan_replayed": plan is not None,
        "step_records": [r.to_dict() for r in out.run.records.values()] if out.run else [],
        "answer_digest": answer_digest(out.answer),
    }
    if rec["split"] == "dev":
        row["gold_plan"] = rec["plan"]
        row["plan_raw"] = out.plan_result.raw          # the planner's replies, so a rejected plan can be read
        row["translation_raw"] = {k: t.raw for k, t in out.translations.items() if any(t.attempt_errors)}   # replies of translations rejected at any attempt
        if out.answer.type != "abstain" and row["outcome"] in ("wrong", "partial_violated"):
            row["got"] = out.answer.value if out.answer.type != "ids" else out.answer.value[:20]
    return row


# ----------------------------------------------------------------------------- report

def summarise(rows: list[dict]) -> str:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["template"]].append(r)
    head = (f"{'template':8s} {'n':>3s} {'plan_ok':>7s} {'plan_eq':>7s} {'tr_ok':>5s} {'correct':>7s} "
            f"{'wrong':>5s} {'partial':>7s} {'abstain':>7s} {'repairs':>7s} {'store_rej':>9s} {'tok_in':>7s} {'tok_out':>7s} {'sec':>6s}")
    lines = [head]
    tot = defaultdict(float)

    def line(name, rs):
        n = len(rs)
        c = lambda f: sum(1 for r in rs if f(r))
        tin = sum(r["usage"]["planner"]["prompt_tokens"] + r["usage"]["translator"]["prompt_tokens"] for r in rs)
        tout = sum(r["usage"]["planner"]["reply_tokens"] + r["usage"]["translator"]["reply_tokens"] for r in rs)
        rep = sum(r["plan_repairs"] + r["translation_repairs"] for r in rs)
        rej = sum(r.get("store_rejections", 0) for r in rs)
        sec = sum(r["total_s"] for r in rs) / n
        return (f"{name:8s} {n:3d} {c(lambda r: r['plan_valid']):7d} {c(lambda r: r['plan_equal']):7d} "
                f"{c(lambda r: r['translation_ok']):5d} {c(lambda r: r['outcome'] == 'correct'):7d} "
                f"{c(lambda r: r['outcome'] == 'wrong'):5d} {c(lambda r: r['outcome'].startswith('partial')):7d} "
                f"{c(lambda r: r['outcome'].startswith('abstain')):7d} {rep:7d} {rej:9d} {tin:7d} {tout:7d} {sec:6.1f}")

    for t in sorted(by):
        lines.append(line(t, by[t]))
    lines.append(line("all", rows))
    return "\n".join(lines)


def bind_summary(rows: list[dict]) -> str:
    """How often the system restricted a step, and why (empty when no policy was used)."""
    ds = [d for r in rows for d in r.get("bind_decisions", [])]
    if not ds:
        return ""
    cnt: dict[tuple, int] = defaultdict(int)
    for d in ds:
        cnt[(d["action"], d["level"])] += 1
    parts = ", ".join(f"{a}/{lv}: {n}" for (a, lv), n in sorted(cnt.items()))
    fb = sum(len(r.get("bind_fallbacks", [])) for r in rows)
    probe = sum(r.get("probe_ms", 0.0) for r in rows) / max(1, len(rows))
    return f"bind decisions ({len(ds)}): {parts}; restricted translations that failed: {fb}; mean probe time {probe:.0f} ms"


def failures(rows: list[dict]) -> str:
    out = []
    for r in rows:
        if r["outcome"] == "correct":
            continue
        why = (r["plan_abstain"] or "") if not r["plan_valid"] else ""
        detail = r["plan_errors"] or r["translation_errors"] or r["step_errors"] or r["reason"] or ""
        out.append(f"{r['question_id']:9s} {r['outcome']:19s} plan_equal={str(r['plan_equal']):5s} {why} {str(detail)[:160]}")
    return "\n".join(out)


# ----------------------------------------------------------------------------- main

EXIT_C6_CONTROL = 3       # Batch 107: the C6 positive control failed and the run was stopped before any question


def build_federation(env=None, store_check: bool = True, bind_policy: str = "none", cap: int = CAP):
    from heterorag.federation.clients import live_clients
    from heterorag.federation.contract import poc_catalogue
    from heterorag.federation.llm_config import (PLANNER_REPLY_LIMIT, TRANSLATOR_REPLY_LIMIT, RoleModels, make_provider,
                                                 reply_bonus)
    from heterorag.federation.pipeline import Federation
    from heterorag.federation.planner import Planner
    from heterorag.federation.plan import Store
    from heterorag.federation.translator import Translator
    from heterorag.layer1.poc_descriptors import (CONTENT_SERVICE_DESCRIPTOR, KNOWLEDGE_GRAPH_DESCRIPTOR,
                                                  USER_ACTIVITY_DESCRIPTOR)
    models = RoleModels.from_env(env)
    desc = {Store.SQL: USER_ACTIVITY_DESCRIPTOR, Store.GRAPH: KNOWLEDGE_GRAPH_DESCRIPTOR,
            Store.DOC: CONTENT_SERVICE_DESCRIPTOR}
    bonus = reply_bonus(env)                         # Batch 116: 0 unless HETERORAG_REPLY_BONUS is set
    pm, tm = make_provider(models.planner, "planner"), make_provider(models.translator, "translator")
    clients = live_clients(env)
    fed = Federation(Planner(pm, desc, max_tokens=PLANNER_REPLY_LIMIT + bonus),
                     Translator(tm, desc, poc_catalogue(), max_tokens=TRANSLATOR_REPLY_LIMIT + bonus,
                                dry_run={s: c.validate for s, c in clients.items()} if store_check else None,
                                c6_clients=clients),     # Batch 107: C6 runs only while the semantic checks are on
                     Executor(clients, cap=cap), bind_policy=BindPolicy(bind_policy))
    return fed, models


def main(argv: list[str] | None = None, federation=None, models=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True, help="validated questions (JSON lines)")
    ap.add_argument("--templates", help="comma-separated template ids (default: all in the file)")
    ap.add_argument("--ids", help="comma-separated question ids")
    ap.add_argument("--limit", type=int, default=0, help="at most this many questions per template")
    ap.add_argument("--plan-from", help="result file of an earlier run: for every question that has a plan there, use that "
                                        "plan and skip the planner (plan replay, so that a comparison of two settings does "
                                        "not include the planner's run-to-run variation)")
    ap.add_argument("--out", required=True, help="JSON output with per-question rows and run metadata")
    ap.add_argument("--bind-policy", choices=[p.value for p in BindPolicy], default="none",
                    help="none: run the planner's plan; cost: the system restricts a step to a sibling's "
                         "identifiers when probes say it is feasible and cheaper (design B); always: ablation")
    ap.add_argument("--cap", type=int, default=CAP, help="hard cap H on the rows of one retrieve step")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run: keep the rows already in --out, redo rows that failed "
                         "because the model API was unreachable, and write the file after every question")
    ap.add_argument("--rerun-setup-failures", action="store_true",
                    help="with --resume: discard rows that failed before any model reply (a missing key, a rejected "
                         "model, a crash) and redo them; without it a file that holds such rows is refused")
    ap.add_argument("--no-store-check", action="store_true",
                    help="ablation: do not ask the stores to check translated queries before execution")
    ap.add_argument("--continue-after-c6-control-failure", action="store_true",
                    help="with the semantic checks on, run even if the C6 positive control fails; the run is marked "
                         "and does not count for F (by default the run stops before any question)")
    args = ap.parse_args(argv)

    recs = [json.loads(l) for l in Path(args.questions).read_text().splitlines() if l.strip()]
    if args.templates:
        want = set(args.templates.split(","))
        recs = [r for r in recs if r["template"] in want]
    if args.ids:
        want = set(args.ids.split(","))
        recs = [r for r in recs if r["question_id"] in want]
    if args.limit:
        seen: dict[str, int] = defaultdict(int)
        kept = []
        for r in recs:
            if seen[r["template"]] < args.limit:
                kept.append(r)
                seen[r["template"]] += 1
        recs = kept
    if not recs:
        print("no questions selected", file=sys.stderr)
        return 2

    if federation is None:
        federation, models = build_federation(store_check=not args.no_store_check, bind_policy=args.bind_policy, cap=args.cap)
    print(f"planner model: {getattr(models, 'planner', '?')}   translator model: {getattr(models, 'translator', '?')}"
          f"   questions: {len(recs)}   (the models the API reports are recorded at the end)", flush=True)

    replay: dict[str, Plan] = load_replay_plans(args.plan_from) if args.plan_from else {}
    if args.plan_from:
        print(f"plan replay: {len(replay)} plans read from {args.plan_from}", flush=True)

    done = resume.load(args.out) if args.resume else {}
    done, dropped, refusal = resume.screen(done, args.out, args.rerun_setup_failures)
    if refusal:
        print(refusal, file=sys.stderr)
        return resume.EXIT_SETUP
    if dropped:
        print(f"{len(dropped)} rows in {args.out} failed before any model reply; they are discarded and redone", flush=True)
    if done:
        print(f"resuming: {len(done)} of {len(recs)} questions already have a result in {args.out}", flush=True)
    try:
        from importlib.metadata import version
        sdk = version("anthropic")
    except Exception:
        sdk = None

    # Batch 107: C6 positive control per store, before any question, whenever the semantic checks are on.
    checks_on = semantic_checks_enabled()
    c6_control = None
    if checks_on and hasattr(federation, "store_clients"):
        from heterorag.federation import c6 as c6mod
        c6_control = c6mod.control(federation.store_clients())
        print(f"C6 positive control: {'ok' if c6_control['ok'] else 'FAILED'} "
              f"{ {k: v.get('why') or 'ok' for k, v in c6_control['stores'].items()} }", flush=True)

    def make_meta(rows):
        seen = federation.models_seen() if hasattr(federation, "models_seen") else {}
        sent = federation.sampling_sent() if hasattr(federation, "sampling_sent") else {}
        return {"models_returned": seen, "sampling_sent": sent, "anthropic_sdk": sdk, "planner_model": getattr(models, "planner", None),
                "translator_model": getattr(models, "translator", None), "store_check": not args.no_store_check,
                "questions_file": args.questions, "cap": args.cap, "bind_policy": args.bind_policy, "n": len(rows),
                "resumed_rows": len(done), "ollama_think": os.environ.get("HETERORAG_OLLAMA_THINK"),
                "ollama_sampling": os.environ.get("HETERORAG_OLLAMA_SAMPLING") or "model",
                # Batch 107: both switches, the C6 control and the C6 counts per store
                "semantic_checks": checks_on, "c6_control": c6_control,
                # with the checks on, a run counts for F only if the control ran and passed (None: checks off)
                "counts_for_F": bool(c6_control and c6_control["ok"]) if checks_on else None,
                "c6_by_store": c6_totals(rows),
                # Batch 116: reply limits, retries, timeout and window per role, as the run used them, and the
                # bonus as set (0 for every registered run except the Gemma thinking-on run)
                "reply_bonus": os.environ.get("HETERORAG_REPLY_BONUS") or "0",
                "providers": federation.provider_settings() if hasattr(federation, "provider_settings") else None,
                "limit_stops": sum(int(r.get("limit_stops") or 0) for r in rows),
                "context_refusals": sum(1 for r in rows if r.get("context_refusal")),
                **thinking_meta(rows, os.environ.get("HETERORAG_OLLAMA_THINK"))}

    if c6_control is not None and not c6_control["ok"] and not args.continue_after_c6_control_failure:
        # an existing --out (for example a run being resumed) is never overwritten: the record goes beside it
        where = Path(args.out) if not Path(args.out).exists() else Path(str(args.out) + ".c6_control_failed.json")
        if where == Path(args.out):
            resume.save(args.out, make_meta([]), [], complete=False)
        else:
            where.write_text(json.dumps({"meta": make_meta([]), "rows": []}, indent=2, default=str))
        print(f"stopped: the C6 positive control failed ({c6_control['stores']}); the run cannot count for F. "
              f"No question was run; the control is recorded in {where}. Use --continue-after-c6-control-failure "
              f"to run anyway (the run is then marked and does not count for F).", file=sys.stderr)
        return EXIT_C6_CONTROL

    guard, setup, rows = resume.Guard(), resume.SetupGuard(), []
    for i, rec in enumerate(recs, 1):
        if rec["question_id"] in done:
            rows.append(done[rec["question_id"]])
            continue
        try:
            row = (run_one(rec, federation, replay[rec["question_id"]]) if rec["question_id"] in replay
                   else run_one(rec, federation))
        except Exception as ex:                                  # a crash is recorded, not hidden
            row = {"question_id": rec["question_id"], "template": rec["template"], "split": rec["split"],
                   "stratum": rec.get("stratum"),
                   "text": rec["text"], "plan_valid": False, "plan_equal": False, "plan_abstain": None,
                   "plan_errors": [], "plan_repairs": 0, "translation_ok": False, "translation_errors": {},
                   "translation_repairs": 0, "store_rejections": 0, "translation_notes": [], "outcome": "abstain_unexpected", "answer_type": "abstain",
                   "guarantee": "none", "reason": f"crash: {type(ex).__name__}: {ex}", "plan": None,
                   "queries": {}, "usage": {"planner": {"prompt_tokens": 0, "reply_tokens": 0},
                                            "translator": {"prompt_tokens": 0, "reply_tokens": 0}},
                   "rows_read": 0, "native_calls": 0, "store_ms": 0.0, "total_s": 0.0, "step_errors": [],
                   "limit_stops": 0, "context_refusal": type(ex).__name__ == "ContextWindowError"}   # Batch 116
            if resume.is_infra_exception(ex):                    # the API could not be reached: not a result
                row["infra"] = True
        rows.append(row)
        tag = f"  [infrastructure failure: not a result] {str(row.get('reason') or '')[:240]}" if row.get("infra") else ""
        print(f"[{i}/{len(recs)}] {row['question_id']:9s} {row['outcome']}{tag}", flush=True)
        later = resume.pending(recs, done, i)               # finished earlier, not reached yet: keep them in the file
        if args.resume or row.get("infra"):
            resume.save(args.out, make_meta(rows + later), rows + later, complete=False)
        if guard.add(row):
            kept = [r for r in rows if not r.get("infra")] + later
            resume.save(args.out, make_meta(kept), kept, complete=False)
            print(f"\nstopped: {guard.n} infrastructure failures in a row (the model API is unreachable). "
                  f"{len(kept)} of {len(recs)} results are saved in {args.out}; start again with --resume.",
                  file=sys.stderr)
            return resume.EXIT_INTERRUPTED
        if setup.add(row):
            kept = [r for r in rows[:-setup.n] if not r.get("infra")] + later
            resume.save(args.out, make_meta(kept), kept, complete=False)
            print(setup.stop_message(rows, len(recs), args.out), file=sys.stderr)
            return resume.EXIT_SETUP

    seen = federation.models_seen() if hasattr(federation, "models_seen") else {}
    configured = {"planner": getattr(models, "planner", None), "translator": getattr(models, "translator", None)}
    for role, names in seen.items():
        want = configured.get(role)
        if want and names and any(not n.startswith(want.rsplit("-", 1)[0]) for n in names):
            print(f"WARNING: {role} was configured as {want} but the API reported {names}", file=sys.stderr)
    finished = resume.is_complete(rows, len(recs))
    resume.save(args.out, make_meta(rows), rows, complete=finished)
    if not finished:
        left = sum(1 for r in rows if r.get("infra"))
        print(f"\n{left} question(s) failed because the model API was unreachable; start again with --resume.",
              file=sys.stderr)
    print()
    print(summarise(rows))
    binds = bind_summary(rows)
    if binds:
        print("\n" + binds)
    bad = failures(rows)
    if bad:
        print("\nnot correct:\n" + bad)
    print("\n" + thinking_line(thinking_meta(rows, os.environ.get("HETERORAG_OLLAMA_THINK"))))
    print(f"\nmodels reported by the API: {seen or 'not available'}")
    print(f"rows written to {args.out}")
    return 0 if finished else resume.EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
