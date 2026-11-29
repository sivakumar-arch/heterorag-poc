"""
benchmark_v2/ollama_think_probe.py
==================================
Toy-prompt check for the conditional Gemma thinking-on run (Batch 116; pre-registration v1.7, section 4,
condition 1): does Ollama count a model's thinking tokens inside ``num_predict``?

    python -m benchmark_v2.ollama_think_probe --model gemma4:31b

One prompt with no data in it is sent with thinking on, temperature 0 and a small reply limit (64 tokens by default).
The script prints what Ollama returns: ``done_reason``, ``eval_count``, ``prompt_eval_count`` and the lengths of the
thinking and of the answer. It touches no store and writes no file.

How to read it. If the reply stops at the limit (``done_reason`` "length") with thinking text present and
``eval_count`` at most the limit, the thinking was counted inside ``num_predict``. If the thinking is long while
``eval_count`` stays within the limit and an answer is still given, it was not. The result informs the reporting only:
the +4,000-token bonus, the 1,800 s timeout and the single retry stay as registered, and replies stopped at the limit
are counted as limit stops and listed apart (decision of 2026-11-29).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

PROMPT = ("A train leaves at 3:40 pm and the trip takes 2 hours and 35 minutes. At what time does it arrive? "
          "Work it out, then give only the time.")


def _get(o, key, default=None):
    return o.get(key, default) if isinstance(o, dict) else getattr(o, key, default)


def probe(client, model: str, num_predict: int, num_ctx: int = 32_768) -> dict:
    r = client.chat(model=model, messages=[{"role": "user", "content": PROMPT}], think=True,
                    options={"num_predict": num_predict, "temperature": 0, "num_ctx": num_ctx})
    msg = _get(r, "message") or {}
    thinking, content = _get(msg, "thinking") or "", _get(msg, "content") or ""
    out = {"model": model, "think": True, "num_predict": num_predict, "done_reason": _get(r, "done_reason"),
           "eval_count": _get(r, "eval_count"), "prompt_eval_count": _get(r, "prompt_eval_count"),
           "thinking_chars": len(thinking), "answer_chars": len(content), "answer": content[:200]}
    ev = out["eval_count"]
    if out["done_reason"] == "length" and thinking and ev is not None and ev <= num_predict:
        out["reading"] = "the reply stopped at the limit with thinking present: thinking counted inside num_predict"
    elif thinking and content and ev is not None and ev <= num_predict and len(thinking) > 4 * num_predict:
        out["reading"] = "long thinking within the limit and an answer given: thinking not counted inside num_predict"
    else:
        out["reading"] = "not decided by this reply; read the fields"
    return out


def main(argv: list[str] | None = None, client=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gemma4:31b")
    ap.add_argument("--num-predict", type=int, default=64)
    ap.add_argument("--host", default=os.environ.get("HETERORAG_OLLAMA_HOST") or "http://localhost:11434")
    args = ap.parse_args(argv)
    if client is None:
        import ollama
        client = ollama.Client(host=args.host)
    print(json.dumps(probe(client, args.model, args.num_predict), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
