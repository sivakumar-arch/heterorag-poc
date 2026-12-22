"""
heterorag/federation/llm_config.py
==================================
Model configuration and cost metering for the planner and the translator
(Interface Specification v2.1, decision D23: cost-first model policy).

Each role has its own model. Defaults are the most cost-effective model; a larger model is
selected only by an explicit setting, so that a result can be attributed to the architecture
or to the model. The legacy variable ``HETERORAG_LLM_MODEL`` (used by the earlier
retrieve-and-generate baseline) is deliberately not read here.

    HETERORAG_PLANNER_MODEL      model of the planner
    HETERORAG_TRANSLATOR_MODEL   model of the translator
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Mapping

from ..llm_provider import LLMProvider, LLMResponse

DEFAULT_MODEL = "claude-haiku-4-5-20251001"


@dataclass(frozen=True)
class RoleModels:
    planner: str = DEFAULT_MODEL
    translator: str = DEFAULT_MODEL

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "RoleModels":
        e = env if env is not None else os.environ
        return cls(planner=e.get("HETERORAG_PLANNER_MODEL") or DEFAULT_MODEL,
                   translator=e.get("HETERORAG_TRANSLATOR_MODEL") or DEFAULT_MODEL)


@dataclass(frozen=True)
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    reply_tokens: int = 0
    thinking_tokens: int = 0
    seconds: float = 0.0
    limit_stops: int = 0            # replies that ended at the token limit (Batch 116)
    max_prompt_tokens: int = 0      # the largest single prompt, in the provider's token count (Batch 116)
    thinking_chars: int = 0         # characters of reasoning text returned (Batch 117)
    thinking_calls: int = 0         # calls whose reply carried any reasoning text (Batch 117)

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.calls + other.calls, self.prompt_tokens + other.prompt_tokens,
                     self.reply_tokens + other.reply_tokens,
                     self.thinking_tokens + other.thinking_tokens, self.seconds + other.seconds,
                     self.limit_stops + other.limit_stops, max(self.max_prompt_tokens, other.max_prompt_tokens),
                     self.thinking_chars + other.thinking_chars, self.thinking_calls + other.thinking_calls)

    def to_dict(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "reply_tokens": self.reply_tokens, "thinking_tokens": self.thinking_tokens,
                "seconds": round(self.seconds, 3), "limit_stops": self.limit_stops,
                "max_prompt_tokens": self.max_prompt_tokens,
                "thinking_chars": self.thinking_chars, "thinking_calls": self.thinking_calls}


class MeteredProvider(LLMProvider):
    """Wraps a provider and records every call. ``call()`` returns the response together with
    the usage of that one call, so concurrent callers can attribute cost per step."""

    def __init__(self, inner: LLMProvider, role: str = ""):
        self.inner, self.role = inner, role
        self._lock = threading.Lock()
        self._total = Usage()
        self._seen: set[str] = set()

    @property
    def models_seen(self) -> list[str]:
        """Model names the API reported for the calls made so far."""
        with self._lock:
            return sorted(self._seen)

    @property
    def sampling_sent(self) -> str:
        """The sampling the provider reports having sent (``temperature``, ``model_default``), or ``unknown``."""
        f = getattr(self.inner, "sampling_sent", None)
        return f() if callable(f) else "unknown"

    @property
    def model(self) -> str:
        return getattr(self.inner, "model", "unknown")

    @property
    def total(self) -> Usage:
        with self._lock:
            return self._total

    def call(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0):
        t0 = time.perf_counter()
        resp: LLMResponse = self.inner.complete(prompt, max_tokens=max_tokens, temperature=temperature)
        u = Usage(1, resp.prompt_tokens, resp.reply_tokens, resp.thinking_tokens,
                  time.perf_counter() - t0, int(getattr(resp, "hit_limit", False)), resp.prompt_tokens or 0,
                  int(getattr(resp, "thinking_chars", 0) or 0), int((getattr(resp, "thinking_chars", 0) or 0) > 0))
        with self._lock:
            self._total = self._total + u
            if resp.model:
                self._seen.add(resp.model)
        return resp, u

    def complete(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> LLMResponse:
        return self.call(prompt, max_tokens=max_tokens, temperature=temperature)[0]


OLLAMA_PREFIX = "ollama:"
DEFAULT_OLLAMA_NUM_CTX = 32768


def split_model(model: str) -> tuple[str, str]:
    """("ollama", "llama3.1:8b") for "ollama:llama3.1:8b"; ("anthropic", model) for every other name."""
    if model.startswith(OLLAMA_PREFIX):
        return "ollama", model[len(OLLAMA_PREFIX):]
    return "anthropic", model


def parse_think(value: str | None):
    """HETERORAG_OLLAMA_THINK: unset or empty keeps the model's own mode (None); false/off/no/0 turn reasoning off,
    true/on/yes/1 turn it on, low/medium/high set the level of a model that has levels."""
    v = (value or "").strip().lower()
    if not v:
        return None
    if v in ("false", "off", "no", "0"):
        return False
    if v in ("true", "on", "yes", "1"):
        return True
    if v in ("low", "medium", "high"):
        return v
    raise ValueError(f"HETERORAG_OLLAMA_THINK={value!r}: use false, true, low, medium or high (or leave it unset)")


# Study 1b, A3 (addendum v0.4, section 2): the vendor's reference sampling for gpt-oss as the study reads it,
# sent to a local model in place of the caller's temperature, all three values on every call. top_k 0 is no
# truncation on Ollama 0.40.8 for gpt-oss:20b (deviations record row 5, check of record, 2026-12-22).
VENDOR_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}


def parse_sampling(value: str | None) -> str:
    """HETERORAG_OLLAMA_SAMPLING: unset, empty or "model" keeps the model's own sampling (the temperature the caller
    passes is NOT sent to a local model; this is what every run before 2026-11-10 did); "zero" sends temperature 0.0,
    which is what the translator and planner ask for; "vendor" (study 1b, A3) sends ``VENDOR_SAMPLING`` instead of
    the caller's temperature. Returned as "model", "zero" or "vendor"."""
    v = (value or "").strip().lower()
    if v in ("", "model", "default"):
        return "model"
    if v in ("zero", "0", "0.0"):
        return "zero"
    if v == "vendor":
        return "vendor"
    raise ValueError(f"HETERORAG_OLLAMA_SAMPLING={value!r}: use zero, vendor or model (or leave it unset)")


def ollama_settings(env: Mapping[str, str] | None = None) -> dict:
    """Host, context window, timeout and reasoning mode for local models (HETERORAG_OLLAMA_HOST, _NUM_CTX,
    _TIMEOUT, _THINK, _SAMPLING). Reasoning tokens count against the reply budget of a call, so a model whose default mode
    reasons at length can spend the whole budget before it writes the answer; the mode is therefore a recorded
    setting of the run, never a silent default."""
    e = env if env is not None else os.environ
    return {"host": e.get("HETERORAG_OLLAMA_HOST") or "http://localhost:11434",
            "num_ctx": int(e.get("HETERORAG_OLLAMA_NUM_CTX") or DEFAULT_OLLAMA_NUM_CTX),
            "timeout": float(e.get("HETERORAG_OLLAMA_TIMEOUT") or 600),
            "think": parse_think(e.get("HETERORAG_OLLAMA_THINK")),
            "sampling": parse_sampling(e.get("HETERORAG_OLLAMA_SAMPLING"))}


def make_provider(model: str, role: str) -> MeteredProvider:
    """A metered provider for one role: Anthropic for a plain model name, a local Ollama model for
    ``ollama:<name>`` (sampling at the model default, a fixed context window, reasoning blocks removed)."""
    from ..llm_provider import AnthropicProvider, OllamaProvider, RetryingProvider
    kind, name = split_model(model)
    if kind == "ollama":
        cfg = ollama_settings()
        vendor = cfg["sampling"] == "vendor"
        inner = OllamaProvider(name, cfg["host"], num_ctx=cfg["num_ctx"], model_default_sampling=cfg["sampling"] == "model",
                               strip_think=True, timeout=cfg["timeout"], think=cfg["think"],
                               fixed_sampling=dict(VENDOR_SAMPLING) if vendor else None)
        return MeteredProvider(RetryingProvider(inner), role=role)
    return MeteredProvider(RetryingProvider(AnthropicProvider(model=model)), role=role)


# Reply limits of the two roles (tokens), as used by every registered run (Batch 116 makes them named constants).
PLANNER_REPLY_LIMIT, TRANSLATOR_REPLY_LIMIT = 2000, 1500


def reply_bonus(env=None) -> int:
    """HETERORAG_REPLY_BONUS: tokens added to the reply limit of both roles, repair calls included (Batch 116).
    Unset or empty: 0. Only the conditional Gemma thinking-on run sets it (4000, registered 2026-11-15)."""
    e = os.environ if env is None else env
    raw = str(e.get("HETERORAG_REPLY_BONUS", "") or "").strip()
    if not raw:
        return 0
    try:
        n = int(raw)
    except ValueError:
        n = -1
    if n < 0:
        raise ValueError(f"HETERORAG_REPLY_BONUS={raw!r}: use a whole number of tokens, 0 or more (or leave it unset)")
    return n


def provider_settings(provider) -> dict:
    """What a role's provider chain runs with, read from the chain (MeteredProvider, RetryingProvider, then the
    provider itself): the effective retry count and, for a local model, the timeout, the context window and the
    calls refused by the context guard. Keys the chain does not have are None."""
    out = {"max_retries": None, "ollama_timeout": None, "num_ctx": None, "context_refusals": None}
    p, seen = provider, 0
    while p is not None and seen < 5:
        if "max_retries" in vars(p):
            out["max_retries"] = p.max_retries
        if "context_refusals" in vars(p):
            out.update(ollama_timeout=p.timeout, num_ctx=p.num_ctx, context_refusals=p.context_refusals)
        p, seen = vars(p).get("inner"), seen + 1
    return out


def semantic_checks_enabled(env=None) -> bool:
    """HETERORAG_SEMANTIC_CHECKS=1 (or true, on, yes) switches on the semantic checks: C0 and R1 to R5 and R7 in the validator (R6, literal coverage, is plan level and only replayed), C5 containment in the executor.
    Off by default, so that a run without the variable is the pipeline as frozen."""
    e = os.environ if env is None else env
    return str(e.get("HETERORAG_SEMANTIC_CHECKS", "")).strip().lower() in ("1", "true", "on", "yes")
