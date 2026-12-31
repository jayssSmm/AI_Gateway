from fastapi.testclient import TestClient

from app.main import create_app
from app.routing.model_classification.classification import ROUTES
from app.semantics.message import ChatResponse


class FakeRouter:
    def __init__(self) -> None:
        self.calls = []

    async def execute(self, request, capability: str, tier: str):
        self.calls.append((request, capability, tier))
        return (
            ChatResponse(
                content="A sample answer",
                model_used="openai/gpt-oss-20b",
                provider="test",
                input_tokens=100,
                output_tokens=50,
                latency_ms=12.0,
            ),
            None,
        )


def test_options_returns_configured_routes():
    with TestClient(create_app(router=FakeRouter())) as client:
        response = client.get("/api/options")

    assert response.status_code == 200
    assert response.json()["tiers"] == sorted({tier for _, tier in ROUTES})


def test_chat_returns_answer_and_actual_usage_cost():
    router = FakeRouter()
    classified_prompts = []

    def fake_classifier(prompt: str) -> tuple[str, float]:
        classified_prompts.append(prompt)
        return "text", 0.12

    with TestClient(create_app(router=router, classifier=fake_classifier)) as client:
        response = client.post(
            "/api/chat",
            json={"prompt": "  Say hello  ", "tier": "economy"},
        )

    assert response.status_code == 200
    result = response.json()
    assert result["answer"] == "A sample answer"
    assert result["model"] == "openai/gpt-oss-20b"
    assert result["classification"] == "text"
    assert result["classificationScore"] == 0.12
    assert result["costUsd"] == (100 * 0.075 + 50 * 0.30) / 1_000_000
    sent_request, capability, tier = router.calls[0]
    assert sent_request.messages[0].content == "Say hello"
    assert (capability, tier) == ("text", "economy")
    assert classified_prompts == ["Say hello"]


def test_chat_rejects_unknown_route_without_calling_router():
    router = FakeRouter()
    with TestClient(
        create_app(router=router, classifier=lambda _: ("reasoning", 0.2))
    ) as client:
        response = client.post(
            "/api/chat",
            json={"prompt": "Hello", "tier": "budget"},
        )

    assert response.status_code == 422
    assert "reasoning" in response.json()["detail"]
    assert router.calls == []


def test_chat_rejects_blank_prompt():
    with TestClient(
        create_app(router=FakeRouter(), classifier=lambda _: ("text", 0.1))
    ) as client:
        response = client.post(
            "/api/chat",
            json={"prompt": "   ", "tier": "economy"},
        )

    assert response.status_code == 422
