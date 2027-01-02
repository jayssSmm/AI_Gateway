import time
from typing import Any, AsyncIterator

from app.adapter.base import ClassifierAdapter, ModelAdapter
from app.adapter.groq_client import create_groq_client
from app.adapter.moderation import policy_result
from app.semantics.message import (
    ChatRequest,
    ChatResponse,
    ChatStreamEvent,
    ClassificationResult,
    ImagePart,
    TextPart,
    UnsupportedInputError,
)
from app_policy.policy import DEFAULT_POLICY


def _to_openai_content(
    content: str | list[TextPart | ImagePart],
) -> str | list[dict[str, Any]]:
    """Convert ChatMessage.content into what Groq's chat API accepts.

    str stays a str. A list of parts becomes OpenAI-style content blocks:
      TextPart  -> {"type": "text", "text": ...}
      ImagePart -> {"type": "image_url", "image_url": {"url": "..."}}
    """
    if isinstance(content, str):
        return content
    blocks = []
    for part in content:
        if isinstance(part, TextPart):
            blocks.append({"type": "text", "text": part.text})
        elif isinstance(part, ImagePart):
            blocks.append({
                "type": "image_url",
                "image_url": {"url": part.as_url()},
            })
        else:
            raise UnsupportedInputError(
                f"unsupported content part: {type(part).__name__}"
            )
    return blocks


class GroqAdapter(ModelAdapter):
    """Base for every Groq chat-completions model."""
    name = "groq"
    default_model: str = "openai/gpt-oss-120b"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.model = model or self.default_model
        self.client = create_groq_client(api_key)

    async def generate(self, request: ChatRequest) -> ChatResponse:
        if request.stream:
            raise ValueError("Use stream() for streaming requests.")

        # request.model is a routing hint ("auto", "fast", ...) resolved by your
        # router BEFORE it picks an adapter. The adapter always uses self.model.

        return await self._complete(
            [
                {"role": message.role, "content": _to_openai_content(message.content)}
                for message in request.messages
            ],
            request.temperature,
            request.max_tokens,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatStreamEvent]:
        messages = [
            {"role": message.role, "content": _to_openai_content(message.content)}
            for message in request.messages
        ]
        start = time.perf_counter()
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=request.temperature,
            max_completion_tokens=request.max_tokens,
            stream=True,
        )
        content: list[str] = []
        input_tokens = 0
        output_tokens = 0
        usage_estimated = True
        finish_reason = None

        async for chunk in stream:
            if chunk.usage is not None:
                input_tokens = chunk.usage.prompt_tokens or 0
                output_tokens = chunk.usage.completion_tokens or 0
                usage_estimated = False
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            finish_reason = choice.finish_reason or finish_reason
            text = choice.delta.content or ""
            if text:
                content.append(text)
                yield ChatStreamEvent(text=text)

        yield ChatStreamEvent(
            response=ChatResponse(
                content="".join(content),
                model_used=self.model,
                provider=self.name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=(time.perf_counter() - start) * 1000,
                finish_reason=finish_reason,
            ),
            usage_estimated=usage_estimated,
        )

    async def _complete(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
    ) -> ChatResponse:
        
        start = time.perf_counter()
        raw = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_tokens,
        )
        latency = (time.perf_counter() - start) * 1000
        return ChatResponse(
            content=raw.choices[0].message.content or "",
            model_used=self.model,
            provider=self.name,
            input_tokens=raw.usage.prompt_tokens,
            output_tokens=raw.usage.completion_tokens,
            latency_ms=latency,
            finish_reason=raw.choices[0].finish_reason,
        )


class GroqGeneralAdapter(GroqAdapter):
    """General-purpose: openai/gpt-oss-120b"""
    default_model = "openai/gpt-oss-120b"


class GroqLightweightAdapter(GroqAdapter):
    """Cheap/fast: openai/gpt-oss-20b"""
    default_model = "openai/gpt-oss-20b"


class GroqVisionAdapter(GroqAdapter):
    default_model = "qwen/qwen3.8-27b"

    async def describe(
        self,
        image_url: str,
        prompt: str = "Describe this image.",
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> ChatResponse:

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }]

        return await self._complete(messages, temperature, max_tokens)


class GroqPromptGuardAdapter(ClassifierAdapter):
    """meta-llama/llama-prompt-guard-2-86m

    This is NOT a chat model. It scores text for injection/jailbreak risk and
    Groq returns the score as the message content (a number as a string).
    """
    name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "meta-llama/llama-prompt-guard-2-86m",
        threshold: float = 0.5,
    ):
        self.model = model
        self.threshold = threshold
        self.client = create_groq_client(api_key)

    async def classify(self, text: str) -> ClassificationResult:
        start = time.perf_counter()
        raw = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": text}],
        )
        latency = (time.perf_counter() - start) * 1000
        content = (raw.choices[0].message.content or "").strip()
        try:
            score = float(content)
        except ValueError:
            # Fail closed: an unparseable guard output must not read as "safe".
            return ClassificationResult(
                flagged=True, score=None, label="unparseable_output",
                raw=content, model_used=self.model, provider=self.name,
                latency_ms=latency,
            )
        return ClassificationResult(
            flagged=score >= self.threshold,
            score=score,
            label="prompt_injection" if score >= self.threshold else "benign",
            raw=content,
            model_used=self.model,
            provider=self.name,
            latency_ms=latency,
        )


class GroqSafeguardAdapter(ClassifierAdapter):
    """openai/gpt-oss-safeguard-20b

    A reasoning model that applies a policy YOU supply. The policy is the
    system prompt; the content to check is the user message.
    """
    name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "openai/gpt-oss-safeguard-20b",
        policy: str | None = None,
    ):
        self.model = model
        self.policy = policy or DEFAULT_POLICY
        self.client = create_groq_client(api_key)

    async def classify(self, text: str) -> ClassificationResult:
        start = time.perf_counter()
        raw = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.policy},
                {"role": "user", "content": text},
            ],
            temperature=0.0,
            max_completion_tokens=512,
        )
        latency = (time.perf_counter() - start) * 1000
        content = (raw.choices[0].message.content or "").strip()
        return policy_result(
            content,
            model=self.model,
            provider=self.name,
            latency_ms=latency,
        )