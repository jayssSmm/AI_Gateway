from pydantic import BaseModel, Field
from typing import Literal

class ChatMessage(BaseModel):
    """A single turn in a conversation, provider-agnostic."""
    role: Literal["system", "user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    """The ONE request shape every client uses, regardless of model."""
    messages: list[ChatMessage]
    model: str = Field(
        default="auto",
        description="A model name, OR a routing hint like 'fast' or 'reasoning'."
    )
    temperature: float = 0.7
    max_tokens: int = 512
    stream: bool = False

class ChatResponse(BaseModel):
    """The ONE response shape every client receives back."""
    content: str
    model_used: str
    provider: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cached: bool = False

class ClassificationResult(BaseModel):
    flagged: bool
    score: float | None = None      # probability-like score when the model gives one
    label: str | None = None        # category / policy label when available
    rationale: str | None = None
    raw: str                        # keep the raw model output for debugging/audit
    model_used: str
    provider: str
    latency_ms: float