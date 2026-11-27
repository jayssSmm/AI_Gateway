from google import genai
from google.genai import types

import time
import json
from app.adapter.groq_Adapter import ClassifierAdapter, ClassificationResult
from app_policy.policy import DEFAULT_POLICY

class GeminiClassifierAdapter(ClassifierAdapter):
    """Base for Gemini models used as policy-driven moderation classifiers.

    Same contract as GroqSafeguardAdapter: the policy is the system
    instruction, the content to check is the user message, and the model
    must answer with JSON. Structured output (response_schema) enforces
    the shape, so no markdown-fence stripping is needed.

    No temperature is sent: it is ignored on 3.6 Flash / 3.5 Flash-Lite
    and later, and future generations may reject it with a 400.
    """
    name = "gemini"
    default_model: str = "gemini-3.8-flash"

    RESPONSE_SCHEMA = {
        "type": "object",
        "properties": {
            "violation": {"type": "integer", "enum": [0, 1]},
            "category": {"type": "string"},
            "rationale": {"type": "string"},
        },
        "required": ["violation", "category", "rationale"],
    }

    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        policy: str | None = None,
        max_output_tokens: int = 512,
    ):
        self.model = model or self.default_model
        self.policy = policy or DEFAULT_POLICY
        self.max_output_tokens = max_output_tokens
        self.client = genai.Client(api_key=api_key)

    async def classify(self, text: str) -> ClassificationResult:
        start = time.perf_counter()
        try:
            raw = await self.client.aio.models.generate_content(
                model=self.model,
                contents=text,
                config=types.GenerateContentConfig(
                    system_instruction=self.policy,
                    response_mime_type="application/json",
                    response_schema=self.RESPONSE_SCHEMA,
                    max_output_tokens=self.max_output_tokens,
                ),
            )
        except Exception as exc:
            # API error, timeout, safety block raised by the SDK, etc.
            # Fail closed: a moderation call that didn't run must not read as "safe".
            latency = (time.perf_counter() - start) * 1000
            return ClassificationResult(
                flagged=True, label="provider_error", raw=str(exc),
                model_used=self.model, provider=self.name, latency_ms=latency,
            )

        latency = (time.perf_counter() - start) * 1000
        # raw.text is None when the response was blocked or empty.
        content = (raw.text or "").strip()
        try:
            data = json.loads(content)
            flagged = bool(int(data.get("violation", 1)))
            return ClassificationResult(
                flagged=flagged,
                label=data.get("category"),
                rationale=data.get("rationale"),
                raw=content,
                model_used=self.model,
                provider=self.name,
                latency_ms=latency,
            )
        except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
            # Fail closed on malformed or empty output.
            return ClassificationResult(
                flagged=True, label="unparseable_output", raw=content,
                model_used=self.model, provider=self.name, latency_ms=latency,
            )


class Gemini38FlashClassifier(GeminiClassifierAdapter):
    """Most capable: best for nuanced policies and multimodal-adjacent context."""
    default_model = "gemini-3.8-flash"


class Gemini36FlashClassifier(GeminiClassifierAdapter):
    """General-purpose mid tier."""
    default_model = "gemini-3.6-flash"


class Gemini35FlashLiteClassifier(GeminiClassifierAdapter):
    """Fast/light: good default for classification and extraction."""
    default_model = "gemini-3.5-flash-lite"


class Gemini31FlashLiteClassifier(GeminiClassifierAdapter):
    """Cheapest option for high-volume, simple checks."""
    default_model = "gemini-3.1-flash-lite"