import pytest

from app.routing import cost_Based
from app.routing.cost_Based import Attempt, ChatStreamEvent, CostRouter
from app.semantics.decision import Candidate, RoutingDecision
from app.semantics.message import ChatResponse
from app.routing.model_classification.classification import ROUTES


class RecordingStore:
    def __init__(self):
        self.attempts = []

    async def record(self, attempt: Attempt):
        self.attempts.append(attempt)


class FakeStreamingAdapter:
    def __init__(self, chunks=None, failure=None, response=None):
        self.chunks = chunks or []
        self.failure = failure
        self.response = response
        self.calls = 0

    async def generate(self, _request):
        raise AssertionError("stream path must not use non-streaming generation")

    async def stream(self, _request):
        self.calls += 1
        for chunk in self.chunks:
            yield ChatStreamEvent(text=chunk)
        if self.failure:
            raise self.failure
        yield ChatStreamEvent(response=self.response)


def response(text, model):
    return ChatResponse(
        content=text,
        model_used=model,
        provider="test",
        input_tokens=12,
        output_tokens=7,
        latency_ms=3,
    )


def fixed_decision(*names):
    candidates = [
        Candidate(
            model=name,
            input_tokens=10,
            output_tokens=8,
            cost_usd=0.001,
        )
        for name in names
    ]
    return RoutingDecision("reasoning", "premium", candidates)


async def collect_stream(router):
    return [
        event
        async for event in router.stream(
            object(),
            "reasoning",
            "premium",
            decision=fixed_decision(*router._adapters),
        )
    ]


def fallback_pair():
    for models in ROUTES.values():
        unique = list(dict.fromkeys(models))
        if len(unique) >= 2:
            return unique[0], unique[1]
    raise AssertionError("ROUTES needs a route with two distinct models")


def test_stream_falls_back_before_any_text_and_records_attempts(run):
    model_a, model_b = fallback_pair()
    first = FakeStreamingAdapter(failure=RuntimeError("provider unavailable"))
    second = FakeStreamingAdapter(
        chunks=["hello", " world"],
        response=response("hello world", model_b),
    )
    store = RecordingStore()
    router = CostRouter({model_a: first, model_b: second}, store)

    events = run(collect_stream(router))

    assert [e.text for e in events if e.text] == ["hello", " world"]
    assert events[-1].response.content == "hello world"
    assert events[-1].response.model_used == model_b
    assert first.calls == second.calls == 1
    assert [a.success for a in store.attempts] == [False, True]
    assert [a.model for a in store.attempts] == [model_a, model_b]
    assert store.attempts[-1].input_tokens == 12
    assert store.attempts[-1].output_tokens == 7


def test_stream_does_not_fallback_after_partial_output(run):
    model_a, model_b = fallback_pair()
    first = FakeStreamingAdapter(
        chunks=["partial"],
        failure=RuntimeError("connection dropped"),
    )
    second = FakeStreamingAdapter(
        chunks=["fallback"],
        response=response("fallback", model_b),
    )
    router = CostRouter({model_a: first, model_b: second}, RecordingStore())
    received = []

    async def consume():
        async for event in router.stream(
            object(),
            "reasoning",
            "premium",
            decision=fixed_decision(model_a, model_b),
        ):
            received.append(event.text)

    with pytest.raises(RuntimeError, match="connection dropped"):
        run(consume())

    assert received == ["partial"]
    assert first.calls == 1
    assert second.calls == 0


def make_estimated_stream(model):
    async def estimated_stream(_request):
        yield ChatStreamEvent(text="hello there")
        yield ChatStreamEvent(
            response=ChatResponse(
                content="hello there",
                model_used=model,
                provider="test",
                input_tokens=0,
                output_tokens=0,
                latency_ms=3,
            ),
            usage_estimated=True,
        )

    return estimated_stream