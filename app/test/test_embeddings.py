import numpy as np
import pytest

from app.routing.model_classification import embeddings


def test_image_prompt_is_classified_as_vision_without_embedding(monkeypatch):
    def unexpected_embedding_call(_texts):
        raise AssertionError("image prompts should not be embedded")

    monkeypatch.setattr(embeddings, "_embed", unexpected_embedding_call)

    assert embeddings.classify("Describe this picture", has_image=True) == (
        "vision",
        0.0,
    )


@pytest.mark.parametrize(
    ("query", "expected_capability"),
    [
        ([1.0, 0.0], "text"),
        ([0.0, 1.0], "reasoning"),
    ],
)
def test_classifies_by_best_similarity(monkeypatch, query, expected_capability):
    monkeypatch.setattr(
        embeddings,
        "_example_vectors",
        lambda: (np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])),
    )
    monkeypatch.setattr(
        embeddings, "_embed", lambda _texts: np.array([query], dtype=float)
    )

    capability, score = embeddings.classify("prompt")

    assert capability == expected_capability
    assert score == (1.0 if expected_capability == "text" else -1.0)


def test_text_is_selected_when_score_equals_margin(monkeypatch):
    monkeypatch.setattr(
        embeddings,
        "_example_vectors",
        lambda: (
            np.array([[1.0, 0.0]]),
            np.array([[1.0 - embeddings.MARGIN, 0.0]]),
        ),
    )
    monkeypatch.setattr(embeddings, "_embed", lambda _texts: np.array([[1.0, 0.0]]))

    capability, score = embeddings.classify("prompt")

    assert score == pytest.approx(embeddings.MARGIN)
    assert capability == "text"


@pytest.mark.parametrize("failure_point", ["examples", "prompt"])
def test_embedding_failure_falls_back_to_reasoning(monkeypatch, caplog, failure_point):
    if failure_point == "examples":
        def fail_examples():
            raise RuntimeError("model unavailable")

        monkeypatch.setattr(embeddings, "_example_vectors", fail_examples)
    else:
        monkeypatch.setattr(
            embeddings,
            "_example_vectors",
            lambda: (np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])),
        )

        def fail_prompt(_texts):
            raise RuntimeError("embedding failed")

        monkeypatch.setattr(embeddings, "_embed", fail_prompt)

    assert embeddings.classify("prompt") == ("reasoning", 0.0)
    assert "Embedding failed; falling back to reasoning" in caplog.text
