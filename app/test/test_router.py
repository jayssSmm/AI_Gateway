#!/usr/bin/env python
"""
Test harness for cost_router.py

  python test_router.py                # offline + live
  python test_router.py --offline      # no network (fake adapters)
  python test_router.py --live         # real Groq / Gemini calls only
  python test_router.py --only vision  # run tests whose name contains "vision"
  python test_router.py --delay 5      # seconds between live calls (free-tier RPM)

Every test runs in named STAGES. When something breaks, the report tells you
the stage, the exception, and the file:line it was raised from, so you can
tell a router bug from an adapter bug from a provider outage.

Live stages:
  BUILD -> ROUTE -> EXECUTE -> VALIDATE -> USAGE   (hard failures)
  ESTIMATE, ANSWER, FALLBACK                       (warnings only: they test
                                                    tokenizers / the model, not
                                                    the router's control flow)
Adjust the import block to your project layout.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import os
import struct
import sys
import time
import traceback
import zlib
from dataclasses import dataclass, field
from typing import Awaitable, Callable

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
TEMPLATE_OVERHEAD = {"openai/gpt-oss-20b": 71, "openai/gpt-oss-120b": 71}


# ===========================================================================
# Helpers: images, requests, adapters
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


RED = lambda x, y: (255, 0, 0)  # noqa: E731
BLUE_RED = lambda x, y: (0, 0, 255) if x < 64 else (255, 0, 0)  # noqa: E731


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
    """Wraps a real adapter so the test can see every attempt, including the
    ones the router swallowed while falling back."""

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
# Live prompt catalogue: category + prompt are explicit on every case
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
    history: list[tuple[str, str]] = field(default_factory=list)  # (role, text)
    images: list[ImagePart] = field(default_factory=list)
    max_tokens: int = 512  # reasoning models burn budget before answering
    expect_any: list[str] = field(default_factory=list)  # soft check, case-insensitive

    def build_request(self) -> ChatRequest:
        msgs: list[ChatMessage] = []
        if self.system:
            msgs.append(ChatMessage(role="system", content=self.system))
        for role, text in self.history:
            msgs.append(ChatMessage(role=role, content=text))
        content = [TextPart(text=self.prompt), *self.images] if self.images else self.prompt
        msgs.append(ChatMessage(role="user", content=content))
        return ChatRequest(messages=msgs, max_tokens=self.max_tokens)


CASES: list[Case] = [
    # ---- text / budget + economy (Gemini lite models first) ----------------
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
         "Translate to Bengali: 'Good morning, how are you?'", max_tokens=512),
    Case("code_generation", "code generation", "text", "economy",
         "Write a Python function is_palindrome(s: str) -> bool that ignores case and "
         "non-alphanumeric characters. Return only code.", expect_any=["def is_palindrome"]),
    Case("creative_writing", "creative writing", "text", "economy",
         "Write a two-line poem about monsoon in Kolkata."),
    Case("tiny_prompt", "edge: minimal input", "text", "budget", "hi", max_tokens=512),
    Case("unicode_emoji", "edge: emoji / unicode", "text", "budget",
         "In one sentence, what does the emoji 🙏 usually mean in Indian texting culture?"),
    Case("long_context", "long input (token counting at scale)", "text", "economy",
         FILLER * 200 + "\n\nIgnore the text above. Reply with the single word: OK",
         max_tokens=512, expect_any=["ok"]),
    Case("multi_turn_system", "multi-turn with system prompt", "text", "economy",
         "What is my name?", system="You are a concise assistant.",
         history=[("user", "My name is Asha."), ("assistant", "Nice to meet you, Asha.")],
         expect_any=["asha"]),
    # ---- reasoning (Groq gpt-oss / qwen). Big max_tokens: reasoning eats budget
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
    # ---- vision (qwen only) -------------------------------------------------
    Case("vision_color_standard", "vision: single image", "vision", "standard",
         "What is the dominant colour of this image? One word.", images=[png_part(RED)],
         max_tokens=512, expect_any=["red"]),
    Case("vision_two_tone_premium", "vision: two-tone image", "vision", "premium",
         "Describe the colours you see in this image.", images=[png_part(BLUE_RED)],
         max_tokens=512, expect_any=["blue", "red"]),
    Case("vision_multi_image", "vision: multiple images", "vision", "standard",
         "How many images are attached, and what colour is each?",
         images=[png_part(RED), png_part(BLUE_RED)], max_tokens=512, expect_any=["red"]),
]


# ===========================================================================
# Test runner with stage tracking
# ===========================================================================
class Tracker:
    def __init__(self) -> None:
        self.stage = "SETUP"
        self.notes: list[str] = []
        self.warnings: list[tuple[str, str]] = []

    def note(self, msg: str) -> None:
        self.notes.append(msg)

    def warn(self, stage: str, msg: str) -> None:
        self.warnings.append((stage, msg))


@dataclass
class Result:
    name: str
    kind: str
    status: str  # PASS / WARN / FAIL / ERROR
    stage: str = ""
    detail: str = ""
    where: str = ""


def _where(exc: BaseException) -> str:
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return ""
    f = frames[-1]
    return f"{os.path.basename(f.filename)}:{f.lineno} in {f.name}()"


async def run_test(name: str, kind: str, header: str, fn: Callable[[Tracker], Awaitable[None]]) -> Result:
    t = Tracker()
    print(f"\n[{kind}] {name}\n  {header}")
    t0 = time.perf_counter()
    try:
        await fn(t)
        res = Result(name, kind, "WARN" if t.warnings else "PASS", t.stage)
    except AssertionError as exc:
        res = Result(name, kind, "FAIL", t.stage, str(exc) or "assertion failed", _where(exc))
    except Exception as exc:  # noqa: BLE001
        res = Result(name, kind, "ERROR", t.stage, f"{type(exc).__name__}: {exc}", _where(exc))

    for n in t.notes:
        print(f"    {n}")
    for stage, msg in t.warnings:
        print(f"    ~ WARN  [{stage}] {msg}")
    icon = {"PASS": "✓", "WARN": "~", "FAIL": "✗", "ERROR": "✗"}[res.status]
    line = f"  {icon} {res.status}  ({time.perf_counter() - t0:.1f}s)"
    if res.status in ("FAIL", "ERROR"):
        line += f"  stage={res.stage}  {res.detail}"
        if res.where:
            line += f"\n      raised at {res.where}"
    print(line)
    res.detail = res.detail or "; ".join(f"[{s}] {m}" for s, m in t.warnings)
    return res


# ===========================================================================
# Live test (one per Case)
# ===========================================================================
def make_live_test(case: Case, base_adapters: dict) -> Callable[[Tracker], Awaitable[None]]:
    async def fn(t: Tracker) -> None:
        t.stage = "BUILD"
        req = case.build_request()

        t.stage = "ROUTE"
        log: list[Attempt] = []
        store = InMemoryUsageStore()
        router = CostRouter({m: RecordingAdapter(a, m, log) for m, a in base_adapters.items()}, store)
        decision = router.route(req, case.capability, case.tier)
        for i, c in enumerate(decision.ranked):
            tag = "primary " if i == 0 else "fallback"
            t.note(f"plan {tag} {c.model:<24} in~{c.input_tokens:<6} out~{c.output_tokens:<5} ${c.cost_usd:.6f}")
        for r in decision.rejected:
            t.note(f"plan rejected {r.model}: {r.reason}")

        t.stage = "EXECUTE"
        try:
            resp, decision = await router.execute(req, case.capability, case.tier)
        finally:
            for a in log:
                if a.ok:
                    t.note(f"call ✓ {a.model} ({a.secs:.1f}s)")
                else:
                    # full provider error (was truncated to 200 chars)
                    t.note(f"call ✗ {a.model} ({a.secs:.1f}s) {type(a.error).__name__}: {str(a.error)[:1500]}")

        t.stage = "VALIDATE"
        assert resp.content and resp.content.strip(), (
            f"empty content from {resp.model_used} (finish_reason={resp.finish_reason}); "
            "for reasoning models raise max_tokens"
        )
        assert resp.input_tokens > 0, f"{resp.model_used} reported input_tokens={resp.input_tokens}"
        assert resp.output_tokens > 0, f"{resp.model_used} reported output_tokens={resp.output_tokens}"
        used = next(a.model for a in reversed(log) if a.ok)
        assert used in [c.model for c in decision.ranked], f"{used} was not a planned candidate"
        t.note(f"reply [{used}] {resp.content.strip()[:120]!r}")

        if used != decision.selected.model:
            first_err = next((a for a in log if not a.ok), None)
            why = f"{type(first_err.error).__name__}: {first_err.error}" if first_err else "unknown"
            t.warn("FALLBACK", f"primary {decision.selected.model} failed, served by {used} ({why[:160]})")

        t.stage = "USAGE"
        u = store.snapshot().get(used)
        assert u is not None, f"usage store has no record for {used}"
        assert u.requests == 1 and u.input_tokens == resp.input_tokens and u.output_tokens == resp.output_tokens, (
            f"usage store {u} != response ({resp.input_tokens} in / {resp.output_tokens} out)"
        )
        assert abs(u.cost_usd - compute_cost(used, resp.input_tokens, resp.output_tokens)) < 1e-12, "cost mismatch"

        # ---- soft checks ----
        est_raw = next(c for c in decision.ranked if c.model == used).input_tokens
        overhead = TEMPLATE_OVERHEAD.get(used, 0)
        est = est_raw + overhead
        diff = abs(est - resp.input_tokens)
        t.note(f"tokens in: estimated {est_raw} (+{overhead} template) vs reported {resp.input_tokens}")
        if diff > 20 and diff / max(resp.input_tokens, 1) > 0.5:
            t.warn("ESTIMATE", f"{used}: input estimate {est} is far from reported {resp.input_tokens} "
                               "(check tokenizer / image cost)")
        if case.expect_any and not any(s.lower() in resp.content.lower() for s in case.expect_any):
            t.warn("ANSWER", f"none of {case.expect_any} found in reply (model quality, not router)")

    return fn


# ===========================================================================
# Offline tests (fake adapters; deterministic)
# ===========================================================================
async def o_pricing_and_tokenizers(t: Tracker) -> None:
    for model in cr.MODELS:
        t.stage = f"PRICING {model}"
        assert model in input_prices, f"{model} missing from input_prices"
        assert model in output_prices, f"{model} missing from output_prices"
        t.stage = f"TOKENIZER {model}"
        n = cr._counter_for(model)("hello world")
        assert isinstance(n, int) and n > 0, f"tokenizer returned {n!r}"


async def o_all_routes_resolve(t: Tracker) -> None:
    router, _, _ = fake_router()
    for (cap, tier) in cr.ROUTES:
        t.stage = f"ROUTE ({cap}, {tier})"
        req = image_request() if cap == "vision" else text_request()
        d = router.route(req, cap, tier)
        costs = [c.cost_usd for c in d.ranked]
        assert costs == sorted(costs), f"not sorted cheapest-first: {costs}"
        t.note(f"({cap}, {tier}) -> {[c.model for c in d.ranked]}")


async def o_respect_route_order(t: Tracker) -> None:
    t.stage = "ROUTE"
    router, _, _ = fake_router(respect_route_order=True)
    d = router.route(text_request(), "text", "economy")
    expected = [m for m in cr.ROUTES[("text", "economy")]]
    assert [c.model for c in d.ranked] == expected, f"{[c.model for c in d.ranked]} != {expected}"


async def o_image_token_accounting(t: Tracker) -> None:
    t.stage = "COUNT"
    one = count_input_tokens(image_request(1), QWEN, True)
    two = count_input_tokens(image_request(2), QWEN, True)
    assert two - one == IMAGE_TOKEN_COST, f"2nd image added {two - one}, expected {IMAGE_TOKEN_COST}"
    ignored = count_input_tokens(image_request(2), QWEN, False)
    assert ignored < one, "images were counted for a model that doesn't support them"


async def o_cost_math(t: Tracker) -> None:
    t.stage = "COST"
    router, _, _ = fake_router()
    d = router.route(text_request("hello there"), "text", "economy")
    for c in d.ranked:
        manual = (c.input_tokens * input_prices[c.model] + c.output_tokens * output_prices[c.model]) / 1e6
        assert abs(c.cost_usd - manual) < 1e-12, f"{c.model}: {c.cost_usd} != {manual}"


async def o_images_need_vision_capability(t: Tracker) -> None:
    t.stage = "ROUTE"
    router, _, _ = fake_router()
    try:
        router.route(image_request(), "text", "economy")
    except NoEligibleModelError as exc:
        assert exc.rejections and all("text-only" in r.reason for r in exc.rejections), exc.rejections
        assert isinstance(exc, UnsupportedInputError)
        return
    raise AssertionError("expected NoEligibleModelError for image under capability='text'")


async def o_no_route(t: Tracker) -> None:
    router, _, _ = fake_router()
    for key in [("vision", "economy"), ("nonsense", "premium"), ("text", "nonsense")]:
        t.stage = f"ROUTE {key}"
        try:
            router.route(text_request(), *key)
        except NoRouteError:
            continue
        raise AssertionError(f"expected NoRouteError for {key}")


async def o_context_window_rejection(t: Tracker) -> None:
    t.stage = "ROUTE"
    model = "openai/gpt-oss-20b"
    router, _, _ = fake_router()
    cr.MODELS[model]["context_window"] = 1
    try:
        try:
            router.route(text_request("hello"), "reasoning", "economy")
        except NoEligibleModelError as exc:
            assert any("context" in r.reason for r in exc.rejections), exc.rejections
            return
        raise AssertionError("expected NoEligibleModelError when context_window=1")
    finally:
        cr.MODELS[model].pop("context_window", None)


async def o_missing_adapter(t: Tracker) -> None:
    t.stage = "ROUTE"
    router, _, _ = fake_router(drop={"openai/gpt-oss-20b"})
    try:
        router.route(text_request(), "reasoning", "economy")
    except NoEligibleModelError as exc:
        assert any("no adapter" in r.reason for r in exc.rejections), exc.rejections
        return
    raise AssertionError("expected NoEligibleModelError for missing adapter")


async def o_fallback_on_error(t: Tracker) -> None:
    for label, exc in [("RuntimeError", RuntimeError("boom")),
                       ("UnsupportedInputError", UnsupportedInputError("nope"))]:
        t.stage = f"ROUTE ({label})"
        plan, _, _ = fake_router()
        d = plan.route(text_request(), "text", "economy")
        primary, second = d.ranked[0].model, d.ranked[1].model

        t.stage = f"EXECUTE ({label})"
        router, adapters, store = fake_router(failing={primary: exc})
        resp, _ = await router.execute(text_request(), "text", "economy")
        assert resp.model_used == second, f"served by {resp.model_used}, expected {second}"
        assert adapters[primary].calls == 1, "primary should be tried exactly once"

        t.stage = f"USAGE ({label})"
        snap = store.snapshot()
        assert primary not in snap and second in snap, f"usage recorded for {list(snap)}"


async def o_all_fail(t: Tracker) -> None:
    t.stage = "EXECUTE"
    plan, _, _ = fake_router()
    names = [c.model for c in plan.route(text_request(), "text", "economy").ranked]
    router, _, store = fake_router(failing={m: RuntimeError(f"down:{m}") for m in names})
    try:
        await router.execute(text_request(), "text", "economy")
    except AllModelsFailedError as exc:
        assert set(exc.errors) == set(names), f"errors for {set(exc.errors)}, expected {set(names)}"
        assert not store.snapshot(), "usage must not be recorded when everything failed"
        return
    raise AssertionError("expected AllModelsFailedError")


async def o_usage_uses_reported_tokens(t: Tracker) -> None:
    t.stage = "EXECUTE"
    router, _, store = fake_router()
    resp, d = await router.execute(text_request(), "text", "economy")
    t.stage = "USAGE"
    u = store.snapshot()[d.selected.model]
    assert (u.input_tokens, u.output_tokens) == (11, 7), f"recorded {u}, adapter reported 11/7"
    assert abs(u.cost_usd - compute_cost(d.selected.model, 11, 7)) < 1e-12


OFFLINE = [
    ("pricing_and_tokenizers", "setup: every model has prices + tokenizer", o_pricing_and_tokenizers),
    ("all_routes_resolve", "every ROUTES key resolves and is sorted by cost", o_all_routes_resolve),
    ("respect_route_order", "respect_route_order=True keeps ROUTES order", o_respect_route_order),
    ("image_token_accounting", f"each image adds exactly {IMAGE_TOKEN_COST} tokens", o_image_token_accounting),
    ("cost_math", "cost == tokens x per-1M price", o_cost_math),
    ("images_need_vision", "image under capability='text' is rejected", o_images_need_vision_capability),
    ("no_route", "unknown (capability, tier) raises NoRouteError", o_no_route),
    ("context_window_rejection", "context_window filter rejects oversized input", o_context_window_rejection),
    ("missing_adapter", "candidate without adapter is rejected", o_missing_adapter),
    ("fallback_on_error", "primary raises -> next candidate serves", o_fallback_on_error),
    ("all_fail", "everything raises -> AllModelsFailedError", o_all_fail),
    ("usage_uses_reported_tokens", "usage billed on provider-reported tokens", o_usage_uses_reported_tokens),
]


# ===========================================================================
# Main
# ===========================================================================
async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="offline tests only")
    ap.add_argument("--live", action="store_true", help="live tests only")
    ap.add_argument("--only", default="", help="substring filter on test name")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between live calls")
    args = ap.parse_args()
    run_offline = args.offline or not args.live
    run_live = args.live or not args.offline

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    results: list[Result] = []

    if run_offline:
        print("=" * 72 + "\nOFFLINE TESTS (fake adapters)\n" + "=" * 72)
        for name, desc, fn in OFFLINE:
            if args.only in name:
                results.append(await run_test(name, "offline", desc, fn))

    if run_live:
        print("\n" + "=" * 72 + "\nLIVE TESTS (real Groq / Gemini calls)\n" + "=" * 72)
        for var in ("GROQ_API_KEY", "GEMINI_API_KEY",):
            print(f"  env {var}: {'set' if os.getenv(var) else 'not set'}")
        try:
            adapters = build_default_adapters()
        except Exception as exc:  # noqa: BLE001
            print(f"  ✗ SETUP: build_default_adapters() failed: {type(exc).__name__}: {exc}")
            print(f"    raised at {_where(exc)}")
            results.append(Result("build_adapters", "live", "ERROR", "SETUP",
                                  f"{type(exc).__name__}: {exc}", _where(exc)))
            adapters = None

        if adapters is not None:
            # PREFLIGHT: every registered adapter must be a chat adapter.
            bad = [m for m, a in adapters.items() if not callable(getattr(a, "generate", None))]
            if bad:
                msg = "adapters without generate(): " + ", ".join(
                    f"{m} ({type(adapters[m]).__name__})" for m in bad)
                print(f"  ✗ PREFLIGHT: {msg}")
                results.append(Result("adapters_have_generate", "live", "ERROR", "PREFLIGHT", msg))

            first = True
            for case in CASES:
                if args.only not in case.name:
                    continue
                if not first:
                    await asyncio.sleep(args.delay)
                first = False
                preview = case.prompt if len(case.prompt) <= 90 else case.prompt[:87] + "..."
                header = (f"category={case.category!r}  capability={case.capability}  tier={case.tier}\n"
                          f"  prompt={preview!r}" + (f"  (+{len(case.images)} image)" if case.images else ""))
                results.append(await run_test(case.name, "live", header, make_live_test(case, adapters)))

    # ---- summary ----
    print("\n" + "=" * 72 + "\nSUMMARY\n" + "=" * 72)
    for r in results:
        extra = f"  stage={r.stage}  {r.detail[:110]}" if r.status != "PASS" else ""
        print(f"  {r.status:<5} [{r.kind:<7}] {r.name}{extra}")
        if r.where and r.status in ("FAIL", "ERROR"):
            print(f"        raised at {r.where}")
    counts = {s: sum(r.status == s for r in results) for s in ("PASS", "WARN", "FAIL", "ERROR")}
    print(f"\n  {counts['PASS']} passed, {counts['WARN']} warnings, {counts['FAIL']} failed, {counts['ERROR']} errors")
    return 1 if counts["FAIL"] or counts["ERROR"] else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))