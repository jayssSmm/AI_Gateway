import json
from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, field_validator
from starlette.responses import StreamingResponse

from app.routing.model_classification.classification import ROUTES
from app.routing.token_price.prices import compute_cost
from app.semantics.message import ChatMessage, ChatRequest

router = APIRouter(prefix="/api")


class ChatSubmission(BaseModel):
    prompt: str
    tier: str

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Prompt must not be blank.")
        return value


@router.get("/options")
def get_options() -> dict[str, list[str]]:
    return {"tiers": sorted({tier for _, tier in ROUTES})}


@router.post("/chat")
async def chat(
    submission: ChatSubmission,
    http_request: Request,
) -> StreamingResponse:
    classify_prompt: Callable[[str], tuple[str, float]] | None = (
        http_request.app.state.classifier
    )
    if classify_prompt is None:
        from app.routing.model_classification.embeddings import classify

        classify_prompt = classify

    capability, classification_score = classify_prompt(submission.prompt)
    route = (capability, submission.tier)
    if route not in ROUTES:
        available_tiers = sorted(
            tier for route_capability, tier in ROUTES
            if route_capability == capability
        )
        raise HTTPException(
            status_code=422,
            detail=(
                f"Prompt classified as {capability!r}, which has no "
                f"{submission.tier!r} tier route. Available tiers: "
                f"{', '.join(available_tiers)}."
            ),
        )

    from app.routing.cost_Based import (
        AllModelsFailedError,
        NoEligibleModelError,
        NoRouteError,
    )

    request = ChatRequest(
        messages=[ChatMessage(role="user", content=submission.prompt)]
    )
    try:
        active_router = http_request.app.state.router
        decision = active_router.route(request, capability, submission.tier)
    except (NoRouteError, NoEligibleModelError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    async def events():
        try:
            async for event in active_router.stream(
                request,
                capability,
                submission.tier,
                decision=decision,
            ):
                if event.response is None:
                    yield "data: " + json.dumps(
                        {"type": "delta", "text": event.text}
                    ) + "\n\n"
                    continue

                response = event.response
                yield "data: " + json.dumps(
                    {
                        "type": "done",
                        "answer": response.content,
                        "model": response.model_used,
                        "classification": capability,
                        "classificationScore": classification_score,
                        "tier": submission.tier,
                        "costUsd": compute_cost(
                            response.model_used,
                            response.input_tokens,
                            response.output_tokens,
                        ),
                        "inputTokens": response.input_tokens,
                        "outputTokens": response.output_tokens,
                        "usageEstimated": event.usage_estimated,
                    }
                ) + "\n\n"
        except AllModelsFailedError:
            yield "data: " + json.dumps(
                {
                    "type": "error",
                    "detail": "All eligible models failed to respond.",
                }
            ) + "\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
