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
    client = TestClient(create_app(router=FakeRouter()))

    response = client.get("/api/options")

    assert response.status_code == 200
    options = {
        item["value"]: item["tiers"]
        for item in response.json()["classifications"]
    }
    for classification, tier in ROUTES:
        assert tier in options[classification]


def test_chat_returns_answer_and_actual_usage_cost():
    router = FakeRouter()
    client = TestClient(create_app(router=router))

    response = client.post(
        "/api/chat",
        json={
            "prompt": "  Say hello  ",
            "classification": "text",
            "tier": "economy",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["answer"] == "A sample answer"
    assert result["model"] == "openai/gpt-oss-20b"
    assert result["costUsd"] == (100 * 0.075 + 50 * 0.30) / 1_000_000
    sent_request, capability, tier = router.calls[0]
    assert sent_request.messages[0].content == "Say hello"
    assert (capability, tier) == ("text", "economy")


def test_chat_rejects_unknown_route_without_calling_router():
    client = TestClient(create_app())

    response = client.post(
        "/api/chat",
        json={
            "prompt": "Hello",
            "classification": "vision",
            "tier": "economy",
        },
    )

    assert response.status_code == 422


def test_chat_rejects_blank_prompt():
    client = TestClient(create_app(router=FakeRouter()))

    response = client.post(
        "/api/chat",
        json={"prompt": "   ", "classification": "text", "tier": "economy"},
    )

    assert response.status_code == 422
