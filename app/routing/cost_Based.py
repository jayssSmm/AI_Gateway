"""
Cost-based router for the AI gateway.

Flow
----
caller passes (request, capability, tier)
  -> ROUTES[(capability, tier)] gives the allowed candidates (the quality floor)
  -> each candidate is filtered (capability, images, context window, pricing)
  -> survivors are costed: input tokens (model-specific tokenizer + images)
     + estimated output tokens, priced per 1M tokens
  -> ranked cheapest-first (ROUTES order breaks ties)
  -> execute() tries them in that order, falling back on error

Adjust the import block to your project layout.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol

# ---- project imports (adjust paths) ---------------------------------------
from app.routing.tokenizer.gemini import count_token_gemini
from app.routing.tokenizer.oss import count_token_oss
from app.routing.tokenizer.qwen import count_token_qwen, IMAGE_TOKEN_COST

from app.routing.token_price.prices import input_prices, output_prices
from app.routing.model_classification.output_cost import estimate_output_tokens
from app.routing.model_classification.classification import MODELS, ROUTES  # the dicts you pasted
from app.semantics.message import (  # the pydantic models you pasted
    ChatRequest,
    ChatResponse,
    UnsupportedInputError,
    to_parts,
)

from app.semantics.decision import *

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class NoRouteError(LookupError):
    """No ROUTES entry for the requested (capability, tier)."""


class NoEligibleModelError(UnsupportedInputError):
    """Routes exist, but every candidate was rejected. `.rejections` says why."""

    def __init__(self, message: str, rejections: list["Rejection"]):
        super().__init__(message)
        self.rejections = rejections


class AllModelsFailedError(RuntimeError):
    """Every eligible candidate raised. `.errors` maps model -> exception."""

    def __init__(self, errors: dict[str, Exception]):
        super().__init__(
            "All candidates failed: "
            + "; ".join(f"{m}: {type(e).__name__}: {e}" for m, e in errors.items())
        )
        self.errors = errors



# ---------------------------------------------------------------------------
# Usage tracking (swap for a DB-backed implementation later)
# ---------------------------------------------------------------------------
class UsageStore(Protocol):
    async def record(
        self, model: str, input_tokens: int, output_tokens: int, cost_usd: float
    ) -> None: ...


@dataclass
class ModelUsage:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0  # "shadow" cost while on free tier


class InMemoryUsageStore:
    """Process-local. For a DB, implement `UsageStore.record` with an INSERT
    (or an upsert on a per-model/per-day row) and pass it to CostRouter."""

    def __init__(self) -> None:
        self._data: dict[str, ModelUsage] = {}
        self._lock = asyncio.Lock()

    async def record(
        self, model: str, input_tokens: int, output_tokens: int, cost_usd: float
    ) -> None:
        async with self._lock:
            u = self._data.setdefault(model, ModelUsage())
            u.requests += 1
            u.input_tokens += input_tokens
            u.output_tokens += output_tokens
            u.cost_usd += cost_usd

    def snapshot(self) -> dict[str, ModelUsage]:
        return dict(self._data)


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------
_COUNTERS: dict[str, Callable[[str], int]] = {}


def _counter_for(model: str) -> Callable[[str], int]:
    """Return a str -> token-count function for `model`.
    gpt-oss and Gemini tokenizers need the model name; Qwen uses its default."""
    if model in _COUNTERS:
        return _COUNTERS[model]
    if model.startswith("openai/"):
        fn = lambda s, m=model: count_token_oss(s, m)  # noqa: E731
    elif model.startswith("gemini"):
        fn = lambda s, m=model: count_token_gemini(s, m)  # noqa: E731
    elif model.startswith("qwen/"):
        fn = lambda s: count_token_qwen(s)  # noqa: E731
    else:
        raise KeyError(f"No tokenizer registered for model {model!r}")
    _COUNTERS[model] = fn
    return fn


def count_input_tokens(request: ChatRequest, model: str, supports_images: bool) -> int:
    """Text via the model's tokenizer + flat IMAGE_TOKEN_COST per image.
    No per-message overhead (text + images only). Images are only counted for
    vision-capable models; others are rejected earlier."""
    count = _counter_for(model)
    total = 0
    for msg in request.messages:
        for part in to_parts(msg.content):
            if part.type == "text":
                total += count(part.text)
            elif supports_images:
                total += IMAGE_TOKEN_COST
    return total


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens * input_prices[model] + output_tokens * output_prices[model]
    ) / 1_000_000


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
class ChatAdapter(Protocol):
    async def generate(self, request: ChatRequest) -> ChatResponse: ...


class CostRouter:
    def __init__(
        self,
        adapters: Mapping[str, ChatAdapter],
        usage_store: UsageStore | None = None,
        respect_route_order: bool = False,
    ) -> None:
        """
        adapters: model name -> adapter instance.
        respect_route_order: if True, keep ROUTES order (primary/fallbacks as
            you listed them) and use cost only for filtering/reporting. Default
            False = rank by estimated cost, ROUTES order as tiebreak.
        """
        self._adapters = adapters
        self._usage = usage_store or InMemoryUsageStore()
        self._respect_order = respect_route_order

    # -- planning -----------------------------------------------------------
    def route(self, request: ChatRequest, capability: str, tier: str) -> RoutingDecision:
        names = ROUTES.get((capability, tier))
        if not names:
            raise NoRouteError(f"No route for capability={capability!r}, tier={tier!r}")

        needs_images = request.has_images
        ranked: list[tuple[float, int, Candidate]] = []
        rejected: list[Rejection] = []

        for idx, name in enumerate(names):
            meta = MODELS.get(name)
            if meta is None:
                rejected.append(Rejection(name, "not in MODELS"))
                continue
            caps = meta["caps"]
            if capability not in caps:
                rejected.append(Rejection(name, f"lacks capability {capability!r}"))
                continue
            if needs_images and "vision" not in caps:
                rejected.append(Rejection(name, "request has images; model is text-only"))
                continue
            if name not in input_prices or name not in output_prices:
                rejected.append(Rejection(name, "no pricing configured"))
                continue
            if name not in self._adapters:
                rejected.append(Rejection(name, "no adapter registered"))
                continue

            in_tok = count_input_tokens(request, name, "vision" in caps)
            out_tok = estimate_output_tokens(name, capability, in_tok, request.max_tokens)

            ctx = meta.get("context_window")  # optional; add to MODELS to enable
            if ctx is not None and in_tok + out_tok > ctx:
                rejected.append(
                    Rejection(name, f"needs ~{in_tok + out_tok} tokens > context {ctx}")
                )
                continue

            cand = Candidate(name, in_tok, out_tok, compute_cost(name, in_tok, out_tok))
            ranked.append((cand.cost_usd, idx, cand))

        if not ranked:
            hint = (
                " (request has images; use capability='vision')"
                if needs_images and capability != "vision"
                else ""
            )
            raise NoEligibleModelError(
                f"No eligible model for ({capability!r}, {tier!r}){hint}: "
                + "; ".join(f"{r.model}: {r.reason}" for r in rejected),
                rejected,
            )

        ranked.sort(key=(lambda t: t[1]) if self._respect_order else (lambda t: (t[0], t[1])))
        return RoutingDecision(capability, tier, [c for _, _, c in ranked], rejected)

    # -- execution with fallback --------------------------------------------
    async def execute(
        self, request: ChatRequest, capability: str, tier: str
    ) -> tuple[ChatResponse, RoutingDecision]:
        decision = self.route(request, capability, tier)
        errors: dict[str, Exception] = {}

        for cand in decision.ranked:
            adapter = self._adapters[cand.model]
            try:
                response = await adapter.generate(request)
            except Exception as exc:  # incl. UnsupportedInputError, rate limits, 5xx
                log.warning("Model %s failed (%s); trying next", cand.model, exc)
                errors[cand.model] = exc
                continue

            # Bill on what the provider reported, not on our estimate.
            await self._usage.record(
                cand.model,
                response.input_tokens,
                response.output_tokens,
                compute_cost(cand.model, response.input_tokens, response.output_tokens),
            )
            return response, decision

        raise AllModelsFailedError(errors)


# ---------------------------------------------------------------------------
# Default wiring
# ---------------------------------------------------------------------------
def build_default_adapters() -> dict[str, ChatAdapter]:
    """Chat adapters only. The Gemini *Classifier* classes are moderation
    adapters (classify()), so Gemini chat goes through GeminiChatAdapter."""
    from app.adapter.google_Adapter import (
        Gemini31FlashLiteClassifier,
        Gemini35FlashLiteClassifier,
        Gemini36FlashClassifier,
        Gemini38FlashClassifier
    )
    from app.adapter.groq_Adapter import (
        GroqGeneralAdapter,
        GroqLightweightAdapter,
        GroqVisionAdapter,
    )

    return {
        "openai/gpt-oss-120b": GroqGeneralAdapter(),
        "openai/gpt-oss-20b": GroqLightweightAdapter(),
        "qwen/qwen3.8-27b": GroqVisionAdapter(),
        "gemini-3.8-flash": Gemini38FlashClassifier(),
        "gemini-3.6-flash": Gemini36FlashClassifier(),
        "gemini-3.5-flash-lite": Gemini35FlashLiteClassifier(),
        "gemini-3.1-flash-lite": Gemini31FlashLiteClassifier(),
    }


# Usage:
#   router = CostRouter(build_default_adapters())
#   response, decision = await router.execute(req, capability="reasoning", tier="economy")
#   decision.selected.cost_usd, decision.rejected  # for logging