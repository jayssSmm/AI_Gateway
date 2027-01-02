import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.adapter.base import ClassifierAdapter, ModelAdapter
from app.adapter.moderation import policy_result
from app.semantics.message import (
    ChatRequest,
    ChatResponse,
    ClassificationResult,
    Content,
    ImagePart,
    TextPart,
    UnsupportedInputError,
    content_text,
    to_parts,
)
from app_policy.policy import DEFAULT_POLICY


def _parts(content: Content) -> list[types.Part]:
    parts: list[types.Part] = []
    for part in to_parts(content):
        if isinstance(part, TextPart):
            parts.append(types.Part.from_text(text=part.text))
        elif isinstance(part, ImagePart):
            parts.append(
                types.Part.from_bytes(
                    data=part.as_bytes(),
                    mime_type=part.media_type,
                )
            )
        else:
            raise UnsupportedInputError(
                f"unsupported content part: {type(part).__name__}"
            )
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
        api_key: str | None = None,
        model: str | None = None,
        policy: str | None = None,
        max_output_tokens: int = 512,
    ):
        load_dotenv()
        api_key = api_key or os.getenv("GEMINI_API_KEY")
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
                system_chunks.append(content_text(m.content))
            else:
                role = "model" if m.role == "assistant" else "user"
                contents.append(types.Content(role=role, parts=_parts(m.content)))

        config = types.GenerateContentConfig(
            system_instruction="\n\n".join(system_chunks) or None,
            max_output_tokens=request.max_tokens,
        )

        start = time.perf_counter()
        raw = await self.client.aio.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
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
        return policy_result(
            raw.text,
            model=self.model,
            provider=self.name,
            latency_ms=latency,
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