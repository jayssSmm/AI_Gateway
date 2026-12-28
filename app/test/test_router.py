"""
Tests for the cost router.

  python -m pytest test_router.py                        # offline only
  python -m pytest test_router.py --run-live             # offline + live (Groq only)
  python -m pytest test_router.py --run-live -m live     # live only
  python -m pytest test_router.py --run-live -k vision --delay 5
  add -rP to see the plan/call logs of passing tests

Live stages (last "stage=" line in captured output shows where it broke):
  BUILD -> ROUTE -> EXECUTE -> VALIDATE -> USAGE   (failures)
  ESTIMATE, ANSWER, FALLBACK                       (RouterWarning only)
"""
from __future__ import annotations

import base64
import struct
import time
import warnings
import zlib
from dataclasses import dataclass, field
from typing import Callable

import pytest

# ---- project imports (adjust paths) ---------------------------------------
from app.routing import cost_Based as cr
from app.routing.cost_Based import (
    AllModelsFailedError,
    CostRouter,
    InMemoryUsageStore,
    NoEligibleModelError,
    NoRouteError,
    build_default_adapters,
    compute_cost,
    count_input_tokens,
)
from app.routing.token_price.prices import IMAGE_TOKEN_COST, input_prices, output_prices
from app.semantics.message import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ImagePart,
    TextPart,
    UnsupportedInputError,
)

QWEN = "qwen/qwen3.8-27b"

# Groq's gpt-oss models wrap requests in a chat template the local tokenizer
# can't see. Observed gap: a constant 71 tokens across three requests.
TEMPLATE_OVERHEAD = {"openai/gpt-oss-20b": 71, "openai/gpt-oss-120b": 71,
                     "qwen/qwen3.8-27b": 12}


class RouterWarning(UserWarning):
    """Soft check: tokenizer or model behaviour, not router control flow."""


# ===========================================================================
# Helpers
# ===========================================================================
def make_png(w: int, h: int, pixel: Callable[[int, int], tuple[int, int, int]]) -> bytes:
    """Tiny dependency-free PNG encoder."""
    raw = b"".join(
        b"\x00" + b"".join(bytes(pixel(x, y)) for x in range(w)) for y in range(h)
    )

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def png_part(pixel) -> ImagePart:
    data = base64.b64encode(make_png(128, 128, pixel)).decode()
    return ImagePart(data=data, media_type="image/png")


def RED(x, y):
    return (255, 0, 0)


def BLUE_RED(x, y):
    return (0, 0, 255) if x < 64 else (255, 0, 0)


def text_request(prompt: str = "hello", max_tokens: int = 64) -> ChatRequest:
    return ChatRequest(messages=[ChatMessage(role="user", content=prompt)], max_tokens=max_tokens)


def image_request(n_images: int = 1, prompt: str = "Describe the image.") -> ChatRequest:
    parts = [TextPart(text=prompt)] + [png_part(RED) for _ in range(n_images)]
    return ChatRequest(messages=[ChatMessage(role="user", content=parts)], max_tokens=64)


class FakeAdapter:
    """Offline stand-in. Raises `exc` if given, else returns fixed token counts."""

    def __init__(self, model: str, exc: Exception | None = None):
        self.model, self.exc, self.calls = model, exc, 0

    async def generate(self, request: ChatRequest) -> ChatResponse:
        self.calls += 1
        if self.exc:
            raise self.exc
        return ChatResponse(
            content="ok", model_used=self.model, provider="fake",
            input_tokens=11, output_tokens=7, latency_ms=1.0,
        )


def fake_router(failing: dict[str, Exception] | None = None, drop: set[str] = frozenset(),
                respect_route_order: bool = False):
    failing = failing or {}
    adapters = {m: FakeAdapter(m, failing.get(m)) for m in cr.MODELS if m not in drop}
    store = InMemoryUsageStore()
    return CostRouter(adapters, store, respect_route_order), adapters, store


@dataclass
class Attempt:
    model: str
    ok: bool
    secs: float
    error: Exception | None = None


class RecordingAdapter:
    """Wraps a real adapter so the test sees every attempt, including swallowed ones."""

    def __init__(self, inner, model: str, log: list[Attempt]):
        self.inner, self.model, self.log = inner, model, log

    async def generate(self, request: ChatRequest) -> ChatResponse:
        t0 = time.perf_counter()
        try:
            resp = await self.inner.generate(request)
        except Exception as exc:
            self.log.append(Attempt(self.model, False, time.perf_counter() - t0, exc))
            raise
        self.log.append(Attempt(self.model, True, time.perf_counter() - t0))
        return resp


# ===========================================================================
# Offline tests
# ===========================================================================
@pytest.mark.parametrize("model", list(cr.MODELS))
def test_pricing_and_tokenizer(model):
    assert model in input_prices
    assert model in output_prices
    n = cr._counter_for(model)("hello world")
    assert isinstance(n, int) and n > 0


@pytest.mark.parametrize("cap,tier", list(cr.ROUTES))
def test_route_resolves_cheapest_first(cap, tier):
    router, _, _ = fake_router()
    req = image_request() if cap == "vision" else text_request()
    costs = [c.cost_usd for c in router.route(req, cap, tier).ranked]
    assert costs == sorted(costs)


def test_no_gemini_configured():
    routed = {m for models in cr.ROUTES.values() for m in models}
    assert not [m for m in routed | set(cr.MODELS) if "gemini" in m]


def test_respect_route_order():
    router, _, _ = fake_router(respect_route_order=True)
    d = router.route(text_request(), "text", "economy")
    assert [c.model for c in d.ranked] == list(cr.ROUTES[("text", "economy")])


def test_image_token_accounting():
    one = count_input_tokens(image_request(1), QWEN, True)
    two = count_input_tokens(image_request(2), QWEN, True)
    assert two - one == IMAGE_TOKEN_COST
    assert count_input_tokens(image_request(2), QWEN, False) < one


def test_cost_math():
    router, _, _ = fake_router()
    for c in router.route(text_request("hello there"), "text", "economy").ranked:
        manual = (c.input_tokens * input_prices[c.model] + c.output_tokens * output_prices[c.model]) / 1e6
        assert c.cost_usd == pytest.approx(manual, abs=1e-12, rel=0)


def test_images_need_vision_capability():
    router, _, _ = fake_router()
    with pytest.raises(NoEligibleModelError) as info:
        router.route(image_request(), "text", "economy")
    assert info.value.rejections
    assert all("text-only" in r.reason for r in info.value.rejections)
    assert isinstance(info.value, UnsupportedInputError)


@pytest.mark.parametrize("cap,tier", [("vision", "economy"), ("nonsense", "premium"), ("text", "nonsense")])
def test_no_route(cap, tier):
    router, _, _ = fake_router()
    with pytest.raises(NoRouteError):
        router.route(text_request(), cap, tier)


def test_context_window_rejection(monkeypatch):
    router, _, _ = fake_router()
    # monkeypatch restores any original value; a manual pop() would delete it
    monkeypatch.setitem(cr.MODELS["openai/gpt-oss-20b"], "context_window", 1)
    with pytest.raises(NoEligibleModelError) as info:
        router.route(text_request("hello"), "reasoning", "economy")
    assert any("context" in r.reason for r in info.value.rejections)


def test_missing_adapter():
    router, _, _ = fake_router(drop={"openai/gpt-oss-20b"})
    with pytest.raises(NoEligibleModelError) as info:
        router.route(text_request(), "reasoning", "economy")
    assert any("no adapter" in r.reason for r in info.value.rejections)


# Text routes have one model, so fallback is tested on a two-model route
FALLBACK_ROUTE = ("reasoning", "premium")


@pytest.mark.parametrize("error", [RuntimeError("boom"), UnsupportedInputError("nope")],
                         ids=lambda e: type(e).__name__)
def test_fallback_on_error(run, error):
    plan, _, _ = fake_router()
    ranked = plan.route(text_request(), *FALLBACK_ROUTE).ranked
    primary, second = ranked[0].model, ranked[1].model

    router, adapters, store = fake_router(failing={primary: error})
    resp, _ = run(router.execute(text_request(), *FALLBACK_ROUTE))

    assert resp.model_used == second
    assert adapters[primary].calls == 1
    snap = store.snapshot()
    assert primary not in snap and second in snap


def test_all_fail(run):
    plan, _, _ = fake_router()
    names = [c.model for c in plan.route(text_request(), *FALLBACK_ROUTE).ranked]
    router, _, store = fake_router(failing={m: RuntimeError(f"down:{m}") for m in names})
    with pytest.raises(AllModelsFailedError) as info:
        run(router.execute(text_request(), *FALLBACK_ROUTE))
    assert set(info.value.errors) == set(names)
    assert not store.snapshot()


def test_usage_uses_reported_tokens(run):
    router, _, store = fake_router()
    _, d = run(router.execute(text_request(), "text", "economy"))
    u = store.snapshot()[d.selected.model]
    assert (u.input_tokens, u.output_tokens) == (11, 7)
    assert u.cost_usd == pytest.approx(compute_cost(d.selected.model, 11, 7), abs=1e-12, rel=0)


# ===========================================================================
# Live prompt catalogue
# ===========================================================================
FILLER = "The quick brown fox jumps over the lazy dog near the river bank every single morning. "


@dataclass
class Case:
    name: str
    category: str
    capability: str
    tier: str
    prompt: str
    system: str | None = None
    history: list[tuple[str, str]] = field(default_factory=list)
    images: list[Callable] = field(default_factory=list)  # pixel functions
    max_tokens: int = 512  # reasoning models burn budget before answering
    expect_any: list[str] = field(default_factory=list)  # soft check

    def build_request(self) -> ChatRequest:
        msgs: list[ChatMessage] = []
        if self.system:
            msgs.append(ChatMessage(role="system", content=self.system))
        for role, text in self.history:
            msgs.append(ChatMessage(role=role, content=text))
        content = self.prompt
        if self.images:
            content = [TextPart(text=self.prompt), *(png_part(p) for p in self.images)]
        msgs.append(ChatMessage(role="user", content=content))
        return ChatRequest(messages=msgs, max_tokens=self.max_tokens)


CASES: list[Case] = [
    Case("factual_qa", "factual Q&A", "text", "economy",
         "What is the capital of France? Answer in one word.", expect_any=["paris"]),
    Case("classification", "classification", "text", "budget",
         "Classify the sentiment of this review as positive, negative or neutral. "
         "Reply with one word only: 'The battery dies in two hours, total waste of money.'",
         expect_any=["negative"]),
    Case("extraction_json", "structured extraction", "text", "budget",
         "Extract name and city as JSON only, no prose: "
         "'Priya Sharma moved from Kolkata to Pune in 2021.'", expect_any=["priya", "pune"]),
    Case("summarization", "summarization", "text", "economy",
         "Summarize in one sentence: Kolkata, formerly Calcutta, is the capital of West Bengal. "
         "It sits on the east bank of the Hooghly River and was the capital of British India until "
         "1911. The city is known for its colonial architecture, its literary and artistic "
         "traditions, the Durga Puja festival, and a street food culture built around kathi rolls, "
         "phuchka and mishti doi. Its trams, the only operating tram network in India, remain a "
         "familiar part of daily life.", expect_any=["kolkata", "calcutta"]),
    Case("translation_bengali", "multilingual / non-Latin script", "text", "economy",
         "Translate to Bengali: 'Good morning, how are you?'"),
    Case("code_generation", "code generation", "text", "economy",
         "Write a Python function is_palindrome(s: str) -> bool that ignores case and "
         "non-alphanumeric characters. Return only code.", expect_any=["def is_palindrome"]),
    Case("creative_writing", "creative writing", "text", "economy",
         "Write a two-line poem about monsoon in Kolkata."),
    Case("tiny_prompt", "edge: minimal input", "text", "budget", "hi"),
    Case("unicode_emoji", "edge: emoji / unicode", "text", "budget",
         "In one sentence, what does the emoji 🙏 usually mean in Indian texting culture?"),
    Case("long_context", "long input (token counting at scale)", "text", "economy",
         FILLER * 200 + "\n\nIgnore the text above. Reply with the single word: OK",
         expect_any=["ok"]),
    Case("multi_turn_system", "multi-turn with system prompt", "text", "economy",
         "What is my name?", system="You are a concise assistant.",
         history=[("user", "My name is Asha."), ("assistant", "Nice to meet you, Asha.")],
         expect_any=["asha"]),
    Case("reasoning_math_premium", "reasoning: math", "reasoning", "premium",
         "A train travels 120 km in 1.5 hours, then 180 km in 2.5 hours. What is its average "
         "speed over the whole trip in km/h? Give the number and one line of reasoning.",
         max_tokens=1024, expect_any=["75"]),
    Case("reasoning_logic_standard", "reasoning: logic", "reasoning", "standard",
         "If all bloops are razzies and all razzies are lazzies, are all bloops definitely "
         "lazzies? Answer yes or no, then explain in one sentence.",
         max_tokens=1024, expect_any=["yes"]),
    Case("reasoning_plan_economy", "reasoning: planning", "reasoning", "economy",
         "Give a 3-step plan to debug a Python web service that is slow under load.",
         max_tokens=1024),
    Case("vision_color_standard", "vision: single image", "vision", "standard",
         "What is the dominant colour of this image? One word.", images=[RED], expect_any=["red"]),
    Case("vision_two_tone_premium", "vision: two-tone image", "vision", "premium",
         "Describe the colours you see in this image.", images=[BLUE_RED],
         expect_any=["blue", "red"]),
    Case("vision_multi_image", "vision: multiple images", "vision", "standard",
         "How many images are attached, and what colour is each?",
         images=[RED, BLUE_RED], expect_any=["red"]),
]


# ===========================================================================
# Live tests
# ===========================================================================
@pytest.fixture(scope="session")
def live_adapters():
    return {m: a for m, a in build_default_adapters().items() if "gemini" not in m}


@pytest.fixture
def throttle(request):
    """Spaces out live tests for free-tier RPM limits."""
    yield
    time.sleep(request.config.getoption("--delay"))


@pytest.mark.live
def test_adapters_have_generate(live_adapters):
    bad = {m: type(a).__name__ for m, a in live_adapters.items()
           if not callable(getattr(a, "generate", None))}
    assert not bad, f"adapters without generate(): {bad}"


def soft(stage: str, msg: str) -> None:
    warnings.warn(f"[{stage}] {msg}", RouterWarning, stacklevel=2)


@pytest.mark.live
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_live(case: Case, live_adapters, run, throttle):
    print(f"stage=BUILD category={case.category!r} route=({case.capability}, {case.tier})")
    req = case.build_request()

    print("stage=ROUTE")
    log: list[Attempt] = []
    store = InMemoryUsageStore()
    router = CostRouter({m: RecordingAdapter(a, m, log) for m, a in live_adapters.items()}, store)
    decision = router.route(req, case.capability, case.tier)
    for i, c in enumerate(decision.ranked):
        tag = "primary " if i == 0 else "fallback"
        print(f"plan {tag} {c.model:<24} in~{c.input_tokens:<6} out~{c.output_tokens:<5} ${c.cost_usd:.6f}")
    for r in decision.rejected:
        print(f"plan rejected {r.model}: {r.reason}")

    print("stage=EXECUTE")
    try:
        resp, decision = run(router.execute(req, case.capability, case.tier))
    finally:
        for a in log:
            err = "" if a.ok else f" {type(a.error).__name__}: {str(a.error)[:1500]}"
            print(f"call {'ok' if a.ok else 'FAILED'} {a.model} ({a.secs:.1f}s){err}")

    print("stage=VALIDATE")
    assert resp.content and resp.content.strip(), (
        f"empty content from {resp.model_used} (finish_reason={resp.finish_reason}); "
        "for reasoning models raise max_tokens"
    )
    assert resp.input_tokens > 0, resp.model_used
    assert resp.output_tokens > 0, resp.model_used
    used = next(a.model for a in reversed(log) if a.ok)
    assert used in [c.model for c in decision.ranked], f"{used} was not a planned candidate"
    print(f"reply [{used}] {resp.content.strip()[:120]!r}")

    if used != decision.selected.model:
        first = next((a for a in log if not a.ok), None)
        why = f"{type(first.error).__name__}: {first.error}" if first else "unknown"
        soft("FALLBACK", f"primary {decision.selected.model} failed, served by {used} ({why[:160]})")

    print("stage=USAGE")
    u = store.snapshot().get(used)
    assert u is not None, f"usage store has no record for {used}"
    assert (u.requests, u.input_tokens, u.output_tokens) == (1, resp.input_tokens, resp.output_tokens)
    assert u.cost_usd == pytest.approx(
        compute_cost(used, resp.input_tokens, resp.output_tokens), abs=1e-12, rel=0)

    est_raw = next(c for c in decision.ranked if c.model == used).input_tokens
    overhead = TEMPLATE_OVERHEAD.get(used, 0)
    diff = abs(est_raw + overhead - resp.input_tokens)
    print(f"tokens in: estimated {est_raw} (+{overhead} template) vs reported {resp.input_tokens}")
    if diff > 20 and diff / max(resp.input_tokens, 1) > 0.5:
        soft("ESTIMATE", f"{used}: estimate {est_raw + overhead} vs reported {resp.input_tokens}")
    if case.expect_any and not any(s.lower() in resp.content.lower() for s in case.expect_any):
        soft("ANSWER", f"none of {case.expect_any} found (model quality, not router)")