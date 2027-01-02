from app.adapter.groq_Adapter import _to_openai_content
from app.adapter.moderation import policy_result
from app.semantics.message import ImagePart, TextPart


def test_openai_content_conversion_preserves_text_and_image_sources():
    url = ImagePart(url="https://example.test/image.png")
    data = ImagePart(data="aW1hZ2U=", media_type="image/png")

    content = _to_openai_content(
        [TextPart(text="inspect"), url, data]
    )

    assert content == [
        {"type": "text", "text": "inspect"},
        {
            "type": "image_url",
            "image_url": {"url": "https://example.test/image.png"},
        },
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,aW1hZ2U="},
        },
    ]


def test_policy_result_parses_policy_json_and_fails_closed():
    result = policy_result(
        '```json\n{"violation": 1, "category": "unsafe", "rationale": "blocked"}\n```',
        model="moderation-model",
        provider="test",
        latency_ms=12.0,
    )

    assert result.flagged is True
    assert result.label == "unsafe"
    assert result.rationale == "blocked"
    assert result.raw.startswith("```json")
    assert result.model_used == "moderation-model"

    malformed = policy_result(
        "not json",
        model="moderation-model",
        provider="test",
        latency_ms=12.0,
    )
    assert malformed.flagged is True
    assert malformed.label == "unparseable_output"
