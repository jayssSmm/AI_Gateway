import asyncio
import json
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi.testclient import TestClient

from app.fastapi.dashboard import _FILTERS_SQL
from app.main import create_app
from app.routing.cost_Based import Attempt
from app.routing.model_classification.classification import ROUTES
from app.routing.sqlite_store import SQLiteUsageStore
from app.semantics.message import ChatResponse, ChatStreamEvent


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

    def route(self, request, capability: str, tier: str):
        return (request, capability, tier)

    async def stream(self, request, capability: str, tier, decision=None):
        self.calls.append((request, capability, tier))
        yield ChatStreamEvent(text="A sample ")
        yield ChatStreamEvent(text="answer")
        yield ChatStreamEvent(
            response=ChatResponse(
                content="A sample answer",
                model_used="openai/gpt-oss-20b",
                provider="test",
                input_tokens=100,
                output_tokens=50,
                latency_ms=12.0,
            )
        )


class FakePool:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.calls = []

    async def fetch(self, query, *args):
        self.calls.append((query, args))
        if query == _FILTERS_SQL:
            return [
                {"model": "model-a", "tier": "economy"},
                {"model": "model-a", "tier": "premium"},
                {"model": "model-b", "tier": "economy"},
            ]

        _, _, _, tier, _, model, _ = args
        matching = []
        for row in self.rows:
            if tier is not None and row["tier"] != tier:
                continue
            if model is not None and row["model"] != model:
                continue
            matching.append(row)
        return matching


def summary_row(bucket_start, model, tier, **overrides):
    row = {
        "bucket_start": bucket_start,
        "model": model,
        "tier": tier,
        "requests": 1,
        "errors": 0,
        "tokens": 150,
        "input_tokens": 100,
        "output_tokens": 50,
        "estimated_failed_tokens": 0,
        "cost_usd": 0.00006,
        "estimated_cost_usd": 0.00003,
        "avg_latency_ms": 240.0,
        "error_types": [],
    }
    row.update(overrides)
    return row


def test_options_returns_configured_tiers():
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
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert [event["type"] for event in events] == ["delta", "delta", "done"]
    assert "".join(event.get("text", "") for event in events) == "A sample answer"
    result = events[-1]
    assert result["answer"] == "A sample answer"
    assert result["model"] == "openai/gpt-oss-20b"
    assert result["classification"] == "text"
    assert result["classificationScore"] == 0.12
    assert result["costUsd"] == (100 * 0.075 + 50 * 0.30) / 1_000_000
    sent_request, capability, tier = router.calls[0]
    assert sent_request.messages[0].content == "Say hello"
    assert (capability, tier) == ("text", "economy")
    assert classified_prompts == ["Say hello"]


def test_chat_rejects_tier_not_available_for_classification():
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


def test_dashboard_filters_returns_distinct_models_and_tiers():
    pool = FakePool()
    with TestClient(create_app(router=FakeRouter(), database=pool)) as client:
        response = client.get("/api/dashboard/filters")

    assert response.status_code == 200
    assert response.json() == {
        "models": ["model-a", "model-b"],
        "tiers": ["economy", "premium"],
    }
    assert pool.calls[0][0] == _FILTERS_SQL


def test_dashboard_summary_defaults_to_hourly_24_hour_window():
    now = datetime.now(timezone.utc)
    current_hour = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    pool = FakePool(
        [
            summary_row(current_hour, "model-a", "economy"),
            summary_row(
                current_hour,
                "model-b",
                "economy",
                requests=1,
                errors=1,
                tokens=0,
                input_tokens=0,
                output_tokens=0,
                estimated_failed_tokens=40,
                cost_usd=0,
                estimated_cost_usd=0.00002,
                avg_latency_ms=75.0,
                error_types=["TimeoutError"],
            ),
        ]
    )
    with TestClient(create_app(router=FakeRouter(), database=pool)) as client:
        response = client.get("/api/dashboard/summary")

    assert response.status_code == 200
    result = response.json()
    assert result["window"] == "24h"
    assert result["bucketSize"] == "hour"
    assert result["filters"] == {"tier": None, "model": None}
    assert result["totals"] == {
        "requests": 2,
        "tokens": 150,
        "errors": 1,
        "costUsd": 0.00006,
    }
    current_point = next(
        point
        for point in result["points"]
        if datetime.fromisoformat(point["timestamp"]) == current_hour
    )
    assert [item["model"] for item in current_point["models"]] == [
        "model-a",
        "model-b",
    ]
    failed_model = current_point["models"][1]
    assert failed_model["estimatedFailedTokens"] == 40
    assert failed_model["avgLatencyMs"] == 75
    assert failed_model["errorTypes"] == ["TimeoutError"]
    query, args = pool.calls[0]
    assert args[0] == "hour"
    assert "created_at >= ?" in query
    assert args[2] - args[1] == timedelta(hours=24)


def test_dashboard_summary_applies_window_tier_and_model_filters():
    now = datetime.now(timezone.utc)
    current_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    pool = FakePool(
        [
            summary_row(current_day, "model-a", "economy"),
            summary_row(current_day, "model-b", "economy"),
            summary_row(current_day, "model-a", "premium"),
        ]
    )
    with TestClient(create_app(router=FakeRouter(), database=pool)) as client:
        response = client.get(
            "/api/dashboard/summary",
            params={"window": "7d", "tier": "economy", "model": "model-a"},
        )

    assert response.status_code == 200
    assert response.json()["bucketSize"] == "day"
    assert response.json()["filters"] == {
        "tier": "economy",
        "model": "model-a",
    }
    assert response.json()["totals"]["requests"] == 1
    assert response.json()["points"][-1]["models"][0]["model"] == "model-a"
    query, args = pool.calls[0]
    assert "tier = ?" in query
    assert "model = ?" in query
    assert args[0] == "day"
    assert args[3:] == ("economy", "economy", "model-a", "model-a")
    assert args[2] - args[1] == timedelta(days=7)


def test_dashboard_summary_returns_zero_filled_buckets_for_empty_data():
    with TestClient(create_app(router=FakeRouter(), database=FakePool())) as client:
        response = client.get("/api/dashboard/summary", params={"window": "30d"})

    assert response.status_code == 200
    result = response.json()
    assert result["totals"] == {
        "requests": 0,
        "tokens": 0,
        "errors": 0,
        "costUsd": 0,
    }
    assert result["bucketSize"] == "day"
    assert all(point["models"] == [] for point in result["points"])
    assert 30 <= len(result["points"]) <= 31


def test_dashboard_summary_rejects_unsupported_window():
    pool = FakePool()
    with TestClient(create_app(router=FakeRouter(), database=pool)) as client:
        response = client.get(
            "/api/dashboard/summary",
            params={"window": "90d"},
        )

    assert response.status_code == 422
    assert pool.calls == []


def test_sqlite_database_starts_and_serves_dashboard(monkeypatch, tmp_path):
    import app.main as main_module

    monkeypatch.setattr(main_module, "build_default_adapters", lambda: {})
    monkeypatch.setenv("SQLITE_DATABASE_PATH", str(tmp_path / "gateway.sqlite3"))

    with TestClient(create_app()) as client:
        filters = client.get("/api/dashboard/filters")

        async def seed_attempts():
            store = SQLiteUsageStore(client.app.state.database)
            await store.record(
                Attempt(
                    request_id=uuid4(),
                    attempt_no=1,
                    model="openai/gpt-oss-120b",
                    capability="reasoning",
                    tier="standard",
                    success=True,
                    error_type=None,
                    latency_ms=32,
                    est_input_tokens=12,
                    est_output_tokens=16,
                    est_cost_usd=0.00005,
                    input_tokens=10,
                    output_tokens=8,
                    cost_usd=0.00004,
                )
            )
            await store.record(
                Attempt(
                    request_id=uuid4(),
                    attempt_no=1,
                    model="openai/gpt-oss-120b",
                    capability="reasoning",
                    tier="standard",
                    success=False,
                    error_type="TimeoutError",
                    latency_ms=75,
                    est_input_tokens=20,
                    est_output_tokens=20,
                    est_cost_usd=0.00002,
                )
            )

        asyncio.run(seed_attempts())
        summary = client.get("/api/dashboard/summary")

    assert filters.status_code == 200
    assert filters.json() == {"models": [], "tiers": []}
    assert summary.status_code == 200
    assert summary.json()["window"] == "24h"
    assert len(summary.json()["points"]) == 25
    assert summary.json()["totals"] == {
        "requests": 2,
        "tokens": 18,
        "errors": 1,
        "costUsd": 0.00004,
    }
