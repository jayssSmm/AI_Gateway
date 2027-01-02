import json

from app.semantics.message import ClassificationResult


def policy_result(
    content: str | None,
    *,
    model: str,
    provider: str,
    latency_ms: float,
) -> ClassificationResult:
    raw = (content or "").strip()
    json_content = raw.removeprefix("```json").removesuffix("```").strip()
    try:
        data = json.loads(json_content)
        if not isinstance(data, dict):
            raise TypeError("Moderation response must be a JSON object")
        return ClassificationResult(
            flagged=bool(int(data.get("violation", 1))),
            label=data.get("category"),
            rationale=data.get("rationale"),
            raw=raw,
            model_used=model,
            provider=provider,
            latency_ms=latency_ms,
        )
    except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
        return ClassificationResult(
            flagged=True,
            label="unparseable_output",
            raw=raw,
            model_used=model,
            provider=provider,
            latency_ms=latency_ms,
        )
