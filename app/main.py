from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from app.routing.model_classification.classification import ROUTES
from app.routing.token_price.prices import compute_cost
from app.semantics.message import ChatMessage, ChatRequest


class ChatSubmission(BaseModel):
    prompt: str
    tier: str
    classification: str

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Prompt must not be blank.")
        return value


@lru_cache(maxsize=1)
def _default_router() -> Any:
    from app.routing.cost_Based import CostRouter, build_default_adapters

    return CostRouter(build_default_adapters())


def create_app(router: Any | None = None) -> FastAPI:
    api = FastAPI(title="AI Gateway")

    @api.get("/api/options")
    def get_options() -> dict[str, list[dict[str, Any]]]:
        routes_by_classification: dict[str, list[str]] = {}
        for classification, tier in ROUTES:
            routes_by_classification.setdefault(classification, []).append(tier)

        return {
            "classifications": [
                {"value": classification, "tiers": tiers}
                for classification, tiers in routes_by_classification.items()
            ]
        }

    @api.post("/api/chat")
    async def chat(submission: ChatSubmission) -> dict[str, Any]:
        route = (submission.classification, submission.tier)
        if route not in ROUTES:
            raise HTTPException(
                status_code=422,
                detail="That classification and tier combination is not available.",
            )

        active_router = router if router is not None else _default_router()

        from app.routing.cost_Based import (
            AllModelsFailedError,
            NoEligibleModelError,
            NoRouteError,
        )

        request = ChatRequest(
            messages=[ChatMessage(role="user", content=submission.prompt)]
        )
        try:
            response, _ = await active_router.execute(
                request,
                capability=submission.classification,
                tier=submission.tier,
            )
        except (NoRouteError, NoEligibleModelError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except AllModelsFailedError as exc:
            raise HTTPException(
                status_code=502,
                detail="All eligible models failed to respond.",
            ) from exc

        return {
            "answer": response.content,
            "model": response.model_used,
            "classification": submission.classification,
            "tier": submission.tier,
            "costUsd": compute_cost(
                response.model_used,
                response.input_tokens,
                response.output_tokens,
            ),
            "inputTokens": response.input_tokens,
            "outputTokens": response.output_tokens,
        }

    return api

app = create_app()
