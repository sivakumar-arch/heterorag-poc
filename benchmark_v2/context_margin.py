"""
benchmark_v2/context_margin.py
==============================
How close the recorded pipeline calls come to the context guard (Batch 116; decision D1 of 2026-11-29, addition 1).

    python -m benchmark_v2.context_margin data/t0_qwen_cost_1.json data/t0_gptoss_cost_1.json \\
        data/t0_mistral_cost_1.json data/t0_gemma4_cost_1.json

Since Batch 116 the guard refuses a local-model call when the estimated prompt plus the reply limit exceeds 90% of
the context window (32,768 tokens by default: 29,491). This script measures, over every row of the files given,
repair calls included, the largest prompt of each role against that bound, with the registered reply limits
(planner 2,000, translator 1,500) and with the thinking-on limits (6,000 and 5,500).

The prompt is in the model's own token count, as the files record it. A file made before Batch 116 records only the
prompt tokens summed over a question's calls of a role; that sum is an upper bound on any single prompt (exact when
the role made one call), and the table says which. The guard itself estimates a prompt at characters / 3, which is
higher than the token count when the text averages more than 3 characters a token. The headroom factor is how many
times larger the guard's estimate could be than the largest recorded prompt before a call would be refused:
(90% of the window - reply limit) / largest prompt. Read-only; prints a table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from heterorag.federation.llm_config import PLANNER_REPLY_LIMIT, TRANSLATOR_REPLY_LIMIT

NUM_CTX = 32_768
THINKING_ON_BONUS = 4_000
ROLES = (("planner", PLANNER_REPLY_LIMIT), ("translator", TRANSLATOR_REPLY_LIMIT))


def largest_prompt(rows: list[dict], role: str) -> tuple[int, str, int]:
    """(the largest single prompt or its upper bound, "exact" or "upper bound", calls counted) over the rows."""
    best, exact, calls = 0, True, 0
    for r in rows:
        u = (r.get("usage") or {}).get(role) or {}
        n = int(u.get("calls") or 0)
        calls += n
        if "max_prompt_tokens" in u:                      # Batch 116 and later: the largest single prompt
            v, ex = int(u["max_prompt_tokens"] or 0), True
        else:                                              # earlier: the sum over the question's calls
            v, ex = int(u.get("prompt_tokens") or 0), n <= 1
        if v > best:
            best, exact = v, ex
        elif v == best and not ex:
            exact = exact and ex
    return best, "exact" if exact else "upper bound", calls


def margins(files: list[str], num_ctx: int = NUM_CTX) -> list[dict]:
    bound = 0.9 * num_ctx
    out = []
    for f in files:
        data = json.loads(Path(f).read_text())
        rows = data.get("rows") or []
        if rows and not any("usage" in r and isinstance(r["usage"], dict) and "planner" in r["usage"] for r in rows):
            raise ValueError(f"{f}: not a pipeline result file (no planner and translator usage)")
        for role, limit in ROLES:
            p, kind, calls = largest_prompt(rows, role)
            for label, reply in (("registered", limit), ("thinking-on", limit + THINKING_ON_BONUS)):
                total = p + reply
                out.append({"file": f, "role": role, "calls": calls, "largest_prompt": p, "kind": kind,
                            "limits": label, "reply_limit": reply, "prompt_plus_reply": total,
                            "bound": bound, "margin": bound - total,
                            "headroom_factor": (bound - reply) / p if p else None})
    return out


def render(rows: list[dict], num_ctx: int) -> str:
    L = [f"Context window {num_ctx} tokens; the guard's bound is 90%: {0.9 * num_ctx:,.0f} tokens.", "",
         "| file | role | calls | largest prompt | limits | reply limit | prompt + reply | margin | headroom factor |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        hf = f"{r['headroom_factor']:.1f}" if r["headroom_factor"] else "n/a"
        L.append(f"| {Path(r['file']).name} | {r['role']} | {r['calls']} | {r['largest_prompt']:,} ({r['kind']}) | "
                 f"{r['limits']} | {r['reply_limit']:,} | {r['prompt_plus_reply']:,} | {r['margin']:,.0f} | {hf} |")
    for label in ("registered", "thinking-on"):
        sel = [r for r in rows if r["limits"] == label and r["largest_prompt"]]
        if sel:
            w = min(sel, key=lambda r: r["margin"])
            L += ["", f"Smallest margin, {label} limits: {w['margin']:,.0f} tokens ({Path(w['file']).name}, {w['role']}: "
                      f"{w['largest_prompt']:,} {w['kind']} + {w['reply_limit']:,}); headroom factor "
                      f"{min(r['headroom_factor'] for r in sel):.1f}."]
    L += ["", "Prompts in the model's own token count. The guard estimates characters / 3; a call is refused only if that "
              "estimate exceeds the recorded prompt by more than the headroom factor."]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="pipeline result files (run_slice)")
    ap.add_argument("--num-ctx", type=int, default=NUM_CTX)
    args = ap.parse_args(argv)
    try:
        rows = margins(args.files, args.num_ctx)
    except (OSError, ValueError) as ex:
        print(f"refused: {ex}", file=sys.stderr)
        return 2
    print(render(rows, args.num_ctx))
    return 0


if __name__ == "__main__":
    sys.exit(main())
