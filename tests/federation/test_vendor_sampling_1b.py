"""Study 1b, A3: the vendor sampling mode (HETERORAG_OLLAMA_SAMPLING=vendor), and proof that the modes `zero` and
`model` send exactly the requests they sent at cp1c-1b-freeze (Siva's condition for cp1c-1b-code-a, deviations
record row 4).

The differential tests read the tagged sources with `git show cp1c-1b-freeze:<path>`, so they need the tag in the
checkout. Where it is missing they are skipped, and a skip is not a pass: the review package must show them passed.
"""
import importlib.util
import os
import subprocess
import sys
import types

import pytest

from heterorag.federation import llm_config
from heterorag.federation.llm_config import VENDOR_SAMPLING, make_provider, parse_sampling
from heterorag.llm_provider import OllamaProvider

TAG = "cp1c-1b-freeze"
# make_provider's construction of the local provider at the tag, copied verbatim; the test below checks that the
# tagged source holds it, so the differential tests construct the tagged provider exactly as the tagged code does.
TAGGED_CALL = ('inner = OllamaProvider(name, cfg["host"], num_ctx=cfg["num_ctx"], '
               'model_default_sampling=cfg["sampling"] != "zero",\n'
               '                               strip_think=True, timeout=cfg["timeout"], think=cfg["think"])')


class FakeClient:
    """Records every chat request; replies with a fixed message."""
    def __init__(self, *a, **kw):
        self.requests = []

    def chat(self, **kw):
        self.requests.append(kw)
        return {"message": {"content": "SELECT 1", "thinking": ""}, "prompt_eval_count": 7, "eval_count": 3,
                "done_reason": "stop"}


@pytest.fixture
def fake_ollama(monkeypatch):
    """A stand-in for the `ollama` package, so that make_provider runs its real code path without a server."""
    made = []

    def client(*a, **kw):
        c = FakeClient()
        made.append(c)
        return c
    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(Client=client))
    return made


def _env(monkeypatch, sampling, think=None):
    for k in ("HETERORAG_OLLAMA_SAMPLING", "HETERORAG_OLLAMA_THINK", "HETERORAG_OLLAMA_NUM_CTX",
              "HETERORAG_OLLAMA_TIMEOUT", "HETERORAG_OLLAMA_HOST"):
        monkeypatch.delenv(k, raising=False)
    if sampling is not None:
        monkeypatch.setenv("HETERORAG_OLLAMA_SAMPLING", sampling)
    if think is not None:
        monkeypatch.setenv("HETERORAG_OLLAMA_THINK", think)


def _ollama_of(metered):
    p = metered
    while not isinstance(p, OllamaProvider):
        p = vars(p)["inner"]
    return p


# ---- the new mode --------------------------------------------------------------------------------------------------

def test_parse_sampling_accepts_vendor_and_keeps_the_old_values():
    assert parse_sampling("vendor") == "vendor" and parse_sampling(" Vendor ") == "vendor"
    assert [parse_sampling(v) for v in (None, "", "model", "default")] == ["model"] * 4
    assert [parse_sampling(v) for v in ("zero", "0", "0.0")] == ["zero"] * 3
    with pytest.raises(ValueError, match="use zero, vendor or model"):
        parse_sampling("hot")


def test_vendor_sampling_values_are_the_registered_ones():
    assert VENDOR_SAMPLING == {"temperature": 1.0, "top_p": 1.0, "top_k": 0}


def test_vendor_mode_sends_all_three_values_in_place_of_the_callers_temperature(monkeypatch, fake_ollama):
    _env(monkeypatch, "vendor")
    prov = make_provider("ollama:gpt-oss:20b", "planner")
    inner = _ollama_of(prov)
    assert inner.fixed_sampling == VENDOR_SAMPLING and inner.model_default_sampling is False
    prov.complete("question", max_tokens=6000, temperature=0.0)
    (req,) = fake_ollama[-1].requests
    assert req == {"model": "gpt-oss:20b", "messages": [{"role": "user", "content": "question"}],
                   "options": {"num_predict": 6000, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "num_ctx": 32768}}
    assert prov.sampling_sent == "temperature=1.0,top_k=0,top_p=1.0"


def test_vendor_mode_ignores_every_temperature_the_caller_passes(monkeypatch, fake_ollama):
    _env(monkeypatch, "vendor")
    prov = make_provider("ollama:gpt-oss:20b", "translator")
    for t in (0.0, 0.7, 2.0):
        prov.complete("q", max_tokens=1500, temperature=t)
    assert all(r["options"]["temperature"] == 1.0 for r in fake_ollama[-1].requests)


def test_vendor_mode_keeps_an_explicit_thinking_setting(monkeypatch, fake_ollama):
    _env(monkeypatch, "vendor", think="false")
    prov = make_provider("ollama:gpt-oss:20b", "planner")
    prov.complete("q", max_tokens=10, temperature=0.0)
    assert fake_ollama[-1].requests[0]["think"] is False


def test_fixed_sampling_is_copied_so_a_later_change_to_the_constant_cannot_alter_a_provider():
    src = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}
    p = OllamaProvider("m", client=FakeClient(), fixed_sampling=src)
    src["top_k"] = 40
    assert p.options(5, 0.0)["top_k"] == 0


def test_an_empty_fixed_sampling_behaves_as_none():
    assert OllamaProvider("m", client=FakeClient(), fixed_sampling={}).fixed_sampling is None


# ---- zero and model: the requests of the tag, written out ----------------------------------------------------------

@pytest.mark.parametrize("sampling,expected_options,sent", [
    ("zero", {"num_predict": 2000, "temperature": 0.0, "num_ctx": 32768}, "temperature"),
    (None, {"num_predict": 2000, "num_ctx": 32768}, "model_default"),
    ("model", {"num_predict": 2000, "num_ctx": 32768}, "model_default"),
])
def test_zero_and_model_send_the_requests_written_out_from_the_tag(monkeypatch, fake_ollama, sampling,
                                                                   expected_options, sent):
    _env(monkeypatch, sampling)
    prov = make_provider("ollama:qwen3:30b-instruct", "planner")
    inner = _ollama_of(prov)
    assert inner.fixed_sampling is None
    prov.complete("question", max_tokens=2000, temperature=0.0)
    (req,) = fake_ollama[-1].requests
    assert req == {"model": "qwen3:30b-instruct", "messages": [{"role": "user", "content": "question"}],
                   "options": expected_options}
    assert prov.sampling_sent == sent


# ---- zero and model: differential against the tagged sources -------------------------------------------------------

def _tagged_source(path):
    root = os.getcwd()
    r = subprocess.run(["git", "show", f"{TAG}:{path}"], cwd=root, capture_output=True, text=True)
    if r.returncode == 0:
        return r.stdout
    alt = os.environ.get("S1B_TAG_SOURCE_DIR")          # only for testing this file away from Siva's checkout
    if alt and os.path.isfile(os.path.join(alt, path)):
        return open(os.path.join(alt, path)).read()
    pytest.skip(f"the tag {TAG} is not available here; this test must pass on the checkout that is tagged")


def _tagged_provider_module():
    name = "tagged_llm_provider_1b"
    if name in sys.modules:
        return sys.modules[name]
    src = _tagged_source("heterorag/llm_provider.py")
    mod = types.ModuleType(name)
    sys.modules[name] = mod                    # dataclasses look their module up by name
    exec(compile(src, "tagged_llm_provider.py", "exec"), mod.__dict__)
    return mod


def test_the_tagged_make_provider_constructs_the_local_provider_as_copied_here():
    assert TAGGED_CALL in _tagged_source("heterorag/federation/llm_config.py")


@pytest.mark.parametrize("sampling", ["zero", "model", None])
@pytest.mark.parametrize("think", [None, "false", "true", "high"])
def test_zero_and_model_requests_equal_the_tagged_providers(monkeypatch, fake_ollama, sampling, think):
    tagged = _tagged_provider_module()
    _env(monkeypatch, sampling, think)
    new = make_provider("ollama:gpt-oss:20b", "planner")
    cfg = llm_config.ollama_settings()
    old_client = FakeClient()
    old = tagged.OllamaProvider("gpt-oss:20b", cfg["host"], num_ctx=cfg["num_ctx"],
                                model_default_sampling=cfg["sampling"] != "zero", strip_think=True,
                                timeout=cfg["timeout"], think=cfg["think"], client=old_client)
    calls = [("plan this", 2000, 0.0), ("translate <think>x</think> this", 1500, 0.0), ("again", 6000, 0.7)]
    for prompt, mt, t in calls:
        r_new = new.complete(prompt, max_tokens=mt, temperature=t)
        r_old = old.complete(prompt, max_tokens=mt, temperature=t)
        assert (r_new.text, r_new.prompt_tokens, r_new.reply_tokens, r_new.stop_reason) == \
               (r_old.text, r_old.prompt_tokens, r_old.reply_tokens, r_old.stop_reason)
    assert fake_ollama[-1].requests == old_client.requests
    assert new.sampling_sent == old.sampling_sent()
    for mt, t in [(1, 0.0), (2000, 0.0), (1500, 1.0)]:
        assert _ollama_of(new).options(mt, t) == old.options(mt, t)


def test_an_instance_made_without_init_still_reports_and_sends_as_at_the_tag():
    p = OllamaProvider.__new__(OllamaProvider)
    p.model_default_sampling, p.num_ctx = False, 32768
    assert p.sampling_sent() == "temperature" and p.options(5, 0.0) == {"num_predict": 5, "temperature": 0.0, "num_ctx": 32768}
