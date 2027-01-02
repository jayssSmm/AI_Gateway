from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from fastapi import APIRouter, Query, Request

router = APIRouter(prefix="/api/dashboard")

_WINDOWS: dict[str, tuple[timedelta, str]] = {
    "24h": (timedelta(hours=24), "hour"),
    "7d": (timedelta(days=7), "day"),
    "30d": (timedelta(days=30), "day"),
}

_SUMMARY_SQL = """
SELECT
    CASE
        WHEN ? = 'hour'
            THEN strftime('%Y-%m-%dT%H:00:00+00:00', created_at)
        ELSE strftime('%Y-%m-%dT00:00:00+00:00', created_at)
    END AS bucket_start,
    model,
    COUNT(*) AS requests,
    SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END) AS errors,
    COALESCE(SUM(CASE WHEN success
        THEN COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0)
        ELSE 0 END), 0) AS tokens,
    COALESCE(SUM(CASE WHEN success = 1 THEN COALESCE(input_tokens, 0) ELSE 0 END), 0) AS input_tokens,
    COALESCE(SUM(CASE WHEN success = 1 THEN COALESCE(output_tokens, 0) ELSE 0 END), 0) AS output_tokens,
    COALESCE(SUM(CASE WHEN success = 0
        THEN est_input_tokens + est_output_tokens
        ELSE 0 END), 0) AS estimated_failed_tokens,
    COALESCE(SUM(CASE WHEN success = 1
        THEN CAST(COALESCE(cost_usd, '0') AS REAL)
        ELSE 0 END), 0) AS cost_usd,
    COALESCE(SUM(CAST(est_cost_usd AS REAL)), 0) AS estimated_cost_usd,
    COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
    GROUP_CONCAT(DISTINCT error_type) AS error_types
FROM llm_attempts
WHERE created_at >= ?
  AND created_at <= ?
  AND (? IS NULL OR tier = ?)
  AND (? IS NULL OR model = ?)
GROUP BY bucket_start, model
ORDER BY bucket_start, model
"""

_FILTERS_SQL = """
SELECT DISTINCT model, tier
FROM llm_attempts
ORDER BY model, tier
"""


def _floor_bucket(value: datetime, bucket_size: str) -> datetime:
    value = value.astimezone(timezone.utc)
    if bucket_size == "hour":
        return value.replace(minute=0, second=0, microsecond=0)
    return value.replace(hour=0, minute=0, second=0, microsecond=0)


def _as_utc(value: datetime | str) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@router.get("/filters")
async def get_dashboard_filters(request: Request) -> dict[str, list[str]]:
    rows = await request.app.state.database.fetch(_FILTERS_SQL)
    return {
        "models": sorted({row["model"] for row in rows}),
        "tiers": sorted({row["tier"] for row in rows}),
    }


@router.get("/summary")
async def get_dashboard_summary(
    request: Request,
    window: Literal["24h", "7d", "30d"] = Query(default="24h"),
    tier: str | None = Query(default=None, min_length=1),
    model: str | None = Query(default=None, min_length=1),
) -> dict[str, Any]:
    duration, bucket_size = _WINDOWS[window]
    end = datetime.now(timezone.utc)
    start = end - duration

    rows = await request.app.state.database.fetch(
        _SUMMARY_SQL,
        bucket_size,
        start,
        end,
        tier,
        tier,
        model,
        model,
    )

    start_bucket = _floor_bucket(start, bucket_size)
    end_bucket = _floor_bucket(end, bucket_size)
    buckets: dict[datetime, dict[str, Any]] = {}
    bucket = start_bucket
    increment = timedelta(hours=1) if bucket_size == "hour" else timedelta(days=1)
    while bucket <= end_bucket:
        buckets[bucket] = {
            "timestamp": bucket.isoformat(),
            "requests": 0,
            "tokens": 0,
            "errors": 0,
            "costUsd": 0.0,
            "models": [],
        }
        bucket += increment

    for row in rows:
        bucket_start = _as_utc(row["bucket_start"])
        point = buckets.get(bucket_start)
        if point is None:
            continue
        error_types = row["error_types"]
        item = {
            "model": row["model"],
            "requests": int(row["requests"]),
            "errors": int(row["errors"]),
            "tokens": int(row["tokens"]),
            "inputTokens": int(row["input_tokens"]),
            "outputTokens": int(row["output_tokens"]),
            "estimatedFailedTokens": int(row["estimated_failed_tokens"]),
            "costUsd": float(row["cost_usd"]),
            "estimatedCostUsd": float(row["estimated_cost_usd"]),
            "avgLatencyMs": float(row["avg_latency_ms"]),
            "errorTypes": (
                error_types.split(",")
                if isinstance(error_types, str)
                else list(error_types or [])
            ),
        }
        point["models"].append(item)
        for field in ("requests", "tokens", "errors"):
            point[field] += item[field]
        point["costUsd"] += item["costUsd"]

    points = list(buckets.values())
    totals = {
        "requests": sum(point["requests"] for point in points),
        "tokens": sum(point["tokens"] for point in points),
        "errors": sum(point["errors"] for point in points),
        "costUsd": sum(point["costUsd"] for point in points),
    }

    return {
        "window": window,
        "bucketSize": bucket_size,
        "filters": {"tier": tier, "model": model},
        "totals": totals,
        "points": points,
    }
