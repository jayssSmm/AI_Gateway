from types import SimpleNamespace

from app.adapter import groq_client
from app.adapter.groq_Adapter import (
    GroqAdapter,
    GroqPromptGuardAdapter,
    GroqSafeguardAdapter,
)
from app.semantics.message import ChatMessage, ChatRequest


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks

    def __aiter__(self):
        self._chunks = iter(self.chunks)
        return self

    async def __anext__(self):
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration


class FakeCompletions:
    def __init__(self, stream):
        self.stream = stream
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return self.stream


async def collect(adapter, request):
    return [event async for event in adapter.stream(request)]


def test_groq_adapters_use_openai_sdk_with_groq_endpoint(monkeypatch):
    calls = []

    def fake_openai_client(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(groq_client, "AsyncOpenAI", fake_openai_client)

    GroqAdapter(api_key="test-key")
    GroqPromptGuardAdapter(api_key="test-key")
    GroqSafeguardAdapter(api_key="test-key")

    assert calls == [
        {
            "api_key": "test-key",
            "base_url": "https://api.groq.com/openai/v1",
        }
    ] * 3


def test_groq_adapter_streams_without_unsupported_stream_options(run):
    chunks = FakeStream(
        [
            SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="hi"),
                        finish_reason=None,
                    )
                ],
            ),
            SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="!"),
                        finish_reason="stop",
                    )
                ],
            ),
        ]
    )
    completions = FakeCompletions(chunks)
    adapter = GroqAdapter.__new__(GroqAdapter)
    adapter.model = "openai/gpt-oss-20b"
    adapter.client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    request = ChatRequest(
        messages=[ChatMessage(role="user", content="hello")]
    )

    events = run(collect(adapter, request))

    assert [event.text for event in events if event.text] == ["hi", "!"]
    assert events[-1].response.content == "hi!"
    assert events[-1].response.finish_reason == "stop"
    assert events[-1].usage_estimated is True
    assert completions.kwargs["stream"] is True
    assert "stream_options" not in completions.kwargs
