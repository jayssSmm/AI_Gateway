from google import genai
from google.genai import types

import base64
import time
import json
from app.adapter.groq_Adapter import ClassifierAdapter, ClassificationResult, ModelAdapter
from app.semantics.message import (
    ChatRequest,
    ChatResponse,
    ImagePart,
    TextPart,
    UnsupportedInputError,
)
from app_policy.policy import DEFAULT_POLICY

import os
from dotenv import load_dotenv

load_dotenv()


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(p.text for p in content if isinstance(p, TextPart))


def _parts(content) -> list[types.Part]:
    if isinstance(content, str):
        return [types.Part.from_text(text=content)]
    parts: list[types.Part] = []
    for p in content:
        if isinstance(p, TextPart):
            parts.append(types.Part.from_text(text=p.text))
        elif isinstance(p, ImagePart):
            parts.append(types.Part.from_bytes(
                data=base64.b64decode(p.data), mime_type=p.media_type))
        else:
            raise UnsupportedInputError(f"unsupported content part: {type(p).__name__}")
    return parts


class GeminiClassifierAdapter(ClassifierAdapter, ModelAdapter):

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
        api_key: str = os.getenv("GEMINI_API_KEY"),
        model: str | None = None,
        policy: str | None = None,
        max_output_tokens: int = 512,
    ):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set (check your .env location)")
        self.model = model or self.default_model
        self.policy = policy or DEFAULT_POLICY
        self.max_output_tokens = max_output_tokens
        self.client = genai.Client(api_key=api_key)

    # ------------------------------------------------------------------
    # Chat (router)
    # ------------------------------------------------------------------
    async def generate(self, request: ChatRequest) -> ChatResponse:
        if request.stream:
            raise NotImplementedError("stream=True is not supported by the Gemini adapter yet")

        system_chunks: list[str] = []
        contents: list[types.Content] = []
        for m in request.messages:
            if m.role == "system":
                system_chunks.append(_text_of(m.content))
            else:
                role = "model" if m.role == "assistant" else "user"
                contents.append(types.Content(role=role, parts=_parts(m.content)))

        config = types.GenerateContentConfig(
            system_instruction="\n\n".join(system_chunks) or None,
            max_output_tokens=request.max_tokens,
        )

        start = time.perf_counter()
        raw = await self.client.aio.models.generate_content(
            model=self.model, contents=contents, config=config,
        )
        latency = (time.perf_counter() - start) * 1000

        usage = raw.usage_metadata
        input_tokens = (usage.prompt_token_count or 0) if usage else 0
        # Thinking tokens are billed as output, so count them.
        output_tokens = ((usage.candidates_token_count or 0)
                         + (usage.thoughts_token_count or 0)) if usage else 0

        return ChatResponse(
            content=(raw.text or ""),
            model_used=self.model,
            provider=self.name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency,
        )

    # ------------------------------------------------------------------
    # Moderation (unchanged)
    # ------------------------------------------------------------------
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