"""
Cost-based router for the AI gateway.

Flow
----
caller passes (request, capability, tier)
  -> ROUTES[(capability, tier)] gives the allowed candidates (the quality floor)
  -> each candidate is filtered (capability, images, context window, pricing)
  -> survivors are costed: input tokens (model-specific tokenizer + images)
     + estimated output tokens, priced per 1M tokens
  -> ranked by ROUTES preference (configured primary before fallbacks)
  -> execute() tries them in that order, falling back on error

Set respect_route_order=False to rank eligible candidates by estimated cost.

Adjust the import block to your project layout.
"""
from __future__ import annotations

from uuid import UUID, uuid4
import time
import logging
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Mapping, Protocol

# ---- project imports (adjust paths) ---------------------------------------
from app.routing.tokenizer.gemini import count_token_gemini
from app.routing.tokenizer.oss import count_token_oss
from app.routing.tokenizer.qwen import count_token_qwen

from app.routing.token_price.prices import compute_cost, input_prices, output_prices, IMAGE_TOKEN_COST
from app.routing.model_classification.output_cost import (
    OUTPUT_BOUNDS,
    estimate_output_tokens,
)
from app.routing.model_classification.classification import MODELS, ROUTES  # the dicts you pasted
from app.semantics.message import (  # the pydantic models you pasted
    ChatRequest,
    ChatResponse,
    ChatStreamEvent,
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

@dataclass
class ModelUsage:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0  # "shadow" cost while on free tier

@dataclass
class Attempt:  # field order matches the INSERT
    request_id: UUID
    attempt_no: int
    model: str
    capability: str
    tier: str
    success: bool
    error_type: str | None
    latency_ms: int
    est_input_tokens: int
    est_output_tokens: int
    est_cost_usd: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None

class UsageStore(Protocol):
    async def record(self, attempt: Attempt) -> None: ...

class InMemoryUsageStore:
    def __init__(self) -> None:
        self._data: dict[str, ModelUsage] = {}

    async def record(self, a: Attempt) -> None:
        if not a.success:
            return
        u = self._data.setdefault(a.model, ModelUsage())
        u.requests += 1
        u.input_tokens += a.input_tokens
        u.output_tokens += a.output_tokens
        u.cost_usd += a.cost_usd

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


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
class ChatAdapter(Protocol):
    async def generate(self, request: ChatRequest) -> ChatResponse: ...

    def stream(self, request: ChatRequest) -> AsyncIterator["ChatStreamEvent"]: ...


class CostRouter:
    def __init__(
        self,
        adapters: Mapping[str, ChatAdapter],
        usage_store: UsageStore | None = None,
        respect_route_order: bool = True,
    ) -> None:
        """
        adapters: model name -> adapter instance.
        respect_route_order: keep ROUTES order (primary/fallbacks as listed)
            instead of reordering eligible models by estimated cost. Defaults
            to True so the configured primary is selected first.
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

    @staticmethod
    def _request_for_candidate(request: ChatRequest, model: str) -> ChatRequest:
        _, model_limit = OUTPUT_BOUNDS[model]
        requested_limit = request.max_tokens
        max_tokens = (
            model_limit
            if requested_limit is None
            else min(requested_limit, model_limit)
        )
        return request.model_copy(update={"max_tokens": max_tokens})

    # -- execution with fallback --------------------------------------------
    async def execute(self, request, capability, tier):
        decision = self.route(request, capability, tier)
        errors: dict[str, Exception] = {}
        request_id = uuid4()

        for no, cand in enumerate(decision.ranked, 1):
            base = (request_id, no, cand.model, capability, tier)
            est = (cand.input_tokens, cand.output_tokens, cand.cost_usd)  # match your Candidate fields
            start = time.perf_counter()
            try:
                candidate_request = self._request_for_candidate(request, cand.model)
                response = await self._adapters[cand.model].generate(candidate_request)
            except Exception as exc:
                ms = int((time.perf_counter() - start) * 1000)
                log.warning("Model %s failed (%s); trying next", cand.model, exc)
                errors[cand.model] = exc
                await self._safe_record(Attempt(*base, False, type(exc).__name__, ms, *est))
                continue

            ms = int((time.perf_counter() - start) * 1000)
            cost = compute_cost(cand.model, response.input_tokens, response.output_tokens)
            await self._safe_record(Attempt(
                *base, True, None, ms, *est,
                response.input_tokens, response.output_tokens, cost))
            return response, decision

        raise AllModelsFailedError(errors)

    async def stream(self, request, capability, tier, decision=None):
        decision = decision or self.route(request, capability, tier)
        errors: dict[str, Exception] = {}
        request_id = uuid4()

        for no, cand in enumerate(decision.ranked, 1):
            adapter = self._adapters[cand.model]
            stream_method = getattr(adapter, "stream", None)
            if stream_method is None:
                errors[cand.model] = NotImplementedError(
                    f"Streaming is not supported by {cand.model}"
                )
                continue

            base = (request_id, no, cand.model, capability, tier)
            estimate = (cand.input_tokens, cand.output_tokens, cand.cost_usd)
            start = time.perf_counter()
            emitted_text = False
            chunks: list[str] = []
            try:
                final_response = None
                usage_estimated = False
                candidate_request = self._request_for_candidate(request, cand.model)
                async for event in stream_method(candidate_request):
                    if event.response is not None:
                        final_response = event.response
                        usage_estimated = event.usage_estimated
                    if event.text:
                        emitted_text = True
                        chunks.append(event.text)
                        yield ChatStreamEvent(text=event.text)

                if final_response is None:
                    raise RuntimeError(
                        f"Streaming adapter for {cand.model} ended without usage metadata"
                    )

                response = final_response.model_copy(
                    update={"content": "".join(chunks) or final_response.content}
                )
                input_tokens = (
                    cand.input_tokens if usage_estimated else response.input_tokens
                )
                output_tokens = (
                    _counter_for(cand.model)("".join(chunks))
                    if usage_estimated
                    else response.output_tokens
                )
                cost = compute_cost(cand.model, input_tokens, output_tokens)
                response = response.model_copy(
                    update={
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                    }
                )
                elapsed_ms = int((time.perf_counter() - start) * 1000)
                await self._safe_record(
                    Attempt(
                        *base,
                        True,
                        None,
                        elapsed_ms,
                        *estimate,
                        None if usage_estimated else input_tokens,
                        None if usage_estimated else output_tokens,
                        None if usage_estimated else cost,
                    )
                )
                yield ChatStreamEvent(
                    response=response,
                    usage_estimated=usage_estimated,
                )
                return
            except Exception as exc:
                elapsed_ms = int((time.perf_counter() - start) * 1000)
                errors[cand.model] = exc
                log.warning("Streaming model %s failed (%s)", cand.model, exc)
                await self._safe_record(
                    Attempt(
                        *base,
                        False,
                        type(exc).__name__,
                        elapsed_ms,
                        *estimate,
                    )
                )
                if emitted_text:
                    raise AllModelsFailedError(errors) from exc

        raise AllModelsFailedError(errors)

    async def _safe_record(self, attempt: Attempt) -> None:
        try:
            await self._usage.record(attempt)
        except Exception:
            log.exception("Could not record usage")

# ---------------------------------------------------------------------------
# Default wiring
# ---------------------------------------------------------------------------
def build_default_adapters() -> dict[str, ChatAdapter]:
    """Chat adapters only. The Gemini *Classifier* classes are moderation
    adapters (classify()), so Gemini chat goes through GeminiChatAdapter."""
    from app.adapter.groq_Adapter import (
        GroqGeneralAdapter,
        GroqLightweightAdapter,
        GroqVisionAdapter,
    )

    return {
        "openai/gpt-oss-120b": GroqGeneralAdapter(),
        "openai/gpt-oss-20b": GroqLightweightAdapter(),
        "qwen/qwen3.8-27b": GroqVisionAdapter(),
    }


# Usage:
#   router = CostRouter(build_default_adapters())
#   response, decision = await router.execute(req, capability="reasoning", tier="economy")
#   decision.selected.cost_usd, decision.rejected  # for logging