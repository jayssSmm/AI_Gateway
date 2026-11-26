
import json
import time
from abc import ABC, abstractmethod

from groq import AsyncGroq 
from app.semantics.message import *


class ModelAdapter(ABC):
    name: str

    @abstractmethod
    async def generate(self, request: ChatRequest) -> ChatResponse: ...


class ClassifierAdapter(ABC):
    name: str

    @abstractmethod
    async def classify(self, text: str) -> ClassificationResult: ...


class GroqAdapter(ModelAdapter):
    """Base for every Groq chat-completions model."""
    name = "groq"
    default_model: str = "openai/gpt-oss-120b"

    def __init__(self, api_key: str, model: str | None = None):
        self.model = model or self.default_model
        self.client = AsyncGroq(api_key=api_key)

    async def generate(self, request: ChatRequest) -> ChatResponse:

        # Streaming has a different return shape; fail loudly instead of
        # silently returning a non-streamed answer to a caller expecting chunks.

        if request.stream:
            raise NotImplementedError("stream=True is not supported by GroqAdapter yet")
        
        # request.model is a routing hint ("auto", "fast", ...) resolved by your
        # router BEFORE it picks an adapter. The adapter always uses self.model.

        return await self._complete(
            [m.model_dump() for m in request.messages],
            request.temperature,
            request.max_tokens,
        )

    async def _complete(
        self, messages: list[dict], temperature: float, max_tokens: int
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
        )


class GroqGeneralAdapter(GroqAdapter):
    """General-purpose: openai/gpt-oss-120b"""
    default_model = "openai/gpt-oss-120b"


class GroqLightweightAdapter(GroqAdapter):
    """Cheap/fast: openai/gpt-oss-20b"""
    default_model = "openai/gpt-oss-20b"


class GroqVisionAdapter(GroqAdapter):
    """Image understanding. Your ChatMessage.content is `str`, so images can't
    ride through generate(). They go through describe() and bypass ChatMessage.
    Verify the model id against Groq's live /models list."""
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
        api_key: str,
        model: str = "meta-llama/llama-prompt-guard-2-86m",
        threshold: float = 0.5,
    ):
        self.model = model
        self.threshold = threshold
        self.client = AsyncGroq(api_key=api_key)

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

    DEFAULT_POLICY = (
        "You are a content moderator. Classify the user content against this policy.\n"
        "Violations: hate/harassment, sexual content involving minors, self-harm "
        "encouragement, violent threats, instructions for serious harm, illegal "
        "activity facilitation.\n"
        'Respond with ONLY JSON: {"violation": 0 or 1, "category": "<name or none>", '
        '"rationale": "<one sentence>"}'
    )

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-safeguard-20b",
        policy: str | None = None,
    ):
        self.model = model
        self.policy = policy or self.DEFAULT_POLICY
        self.client = AsyncGroq(api_key=api_key)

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
        content_json = content.removeprefix("```json").removesuffix("```").strip()
        try:
            data = json.loads(content_json)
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
        except (json.JSONDecodeError, ValueError, TypeError):
            # Fail closed on malformed output.
            return ClassificationResult(
                flagged=True, label="unparseable_output", raw=content,
                model_used=self.model, provider=self.name, latency_ms=latency,
            )