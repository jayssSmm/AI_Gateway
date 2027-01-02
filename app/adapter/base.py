from abc import ABC, abstractmethod

from app.semantics.message import (
    ChatRequest,
    ChatResponse,
    ClassificationResult,
)


class ModelAdapter(ABC):
    name: str

    @abstractmethod
    async def generate(self, request: ChatRequest) -> ChatResponse: ...


class ClassifierAdapter(ABC):
    name: str

    @abstractmethod
    async def classify(self, text: str) -> ClassificationResult: ...
