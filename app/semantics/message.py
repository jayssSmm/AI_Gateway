import base64
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator


class UnsupportedInputError(ValueError):
    """Raised when an adapter is handed input it can't process (e.g. an image
    sent to a text-only model). WHY: a distinct type lets the router catch it
    and re-route to a vision-capable adapter instead of crashing or, worse,
    silently dropping the image."""


# --- Content parts -----------------

class TextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ImagePart(BaseModel):
    type: Literal["image"] = "image"
    url: str | None = None          # http(s) URL, or an existing data: URL
    data: str | None = None         # raw base64 (no "data:" prefix)
    media_type: str | None = None   # "image/png", "image/jpeg", ...

    @model_validator(mode="after")
    def _validate_source(self):
        if (self.url is None) == (self.data is None):
            raise ValueError("ImagePart needs exactly one of `url` or `data`")
        if self.data is not None and not self.media_type:
            raise ValueError("`media_type` is required when sending base64 `data`")
        return self

    def as_url(self) -> str:
        """OpenAI/Groq-style image_url value (URL or data: URL)."""
        if self.data is not None:
            return f"data:{self.media_type};base64,{self.data}"
        return self.url  # type: ignore[return-value]

    def as_bytes(self) -> bytes:
        if self.data is None:
            raise UnsupportedInputError("This provider needs base64 `data`, not a `url`")
        return base64.b64decode(self.data)


ContentPart = Annotated[TextPart | ImagePart, Field(discriminator="type")]
Content = str | list[ContentPart]


def to_parts(content: Content) -> list[TextPart | ImagePart]:
    return [TextPart(text=content)] if isinstance(content, str) else content


def content_has_images(content: Content) -> bool:
    return not isinstance(content, str) and any(p.type == "image" for p in content)


def content_text(content: Content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(p.text for p in content if p.type == "text")


# --- Chat ----------

class ChatMessage(BaseModel):
    """A single turn in a conversation, provider-agnostic."""
    role: Literal["system", "user", "assistant"]

    content: Content

    @model_validator(mode="after")
    def _images_only_from_user(self):
        if self.role != "user" and content_has_images(self.content):
            raise ValueError("Images are only allowed in user messages")
        return self

    @property
    def text(self) -> str:
        return content_text(self.content)

    @property
    def has_images(self) -> bool:
        return content_has_images(self.content)


class ChatRequest(BaseModel):
    """The ONE request shape every client uses, regardless of model."""
    """What gest send to the llm"""
    messages: list[ChatMessage]
    model: str = Field(
        default="auto",
        description="A model name, OR a routing hint like 'fast' or 'reasoning'."
    )

    temperature: float | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    stream: bool = False

    @property
    def has_images(self) -> bool:
        return any(m.has_images for m in self.messages)


class ChatResponse(BaseModel):
    """The ONE response shape every client receives back."""
    """What the llm says back"""
    content: str
    model_used: str
    provider: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cached: bool = False

    finish_reason: str | None = None


@dataclass
class ChatStreamEvent:
    text: str = ""
    response: ChatResponse | None = None
    usage_estimated: bool = False


# --- Classification 

class ClassificationResult(BaseModel):
    flagged: bool
    score: float | None = None
    label: str | None = None
    rationale: str | None = None
    raw: str
    model_used: str
    provider: str
    latency_ms: float
    # NEW. WHY: `flagged=True` currently means either "violates policy" or
    # "the classifier failed and we fail closed". The router needs to tell
    # them apart to retry or fall back instead of blocking a user for a
    # provider outage. `label` carries the reason (unparseable_output,
    # provider_error).
    failed_closed: bool = False