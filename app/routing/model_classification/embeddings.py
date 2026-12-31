"""Pick a capability ("text", "reasoning" or "vision") for a prompt."""
import logging
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

logger = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MARGIN = 0.05  # untested starting value: tune on your own prompts

TEXT_EXAMPLES = [
    'Fix the grammar: "He don\'t has no time."',
    "Extract the email address from this message.",
    "Turn this comma-separated list into JSON.",
    "Is this review positive or negative?",
    "Summarise this paragraph in two lines.",
    'Translate "Where is the library?" into Hindi.',
    "Rewrite this email to sound more polite.",
    "Give this article a title.",
    "Convert these dates to YYYY-MM-DD.",
    "Is this message a complaint, a question or feedback?",
]

REASONING_EXAMPLES = [
    "Why does my API slow down only under concurrent requests?",
    "Design a database schema for hostel bookings without double booking.",
    "Find the race condition in this function.",
    "Compare Redis and Postgres for this job queue and pick one.",
    "Prove that the sum of the first n odd numbers is n squared.",
    "This query uses an index locally but not in production. Why?",
    "Plan a migration that renames a column with no downtime.",
    "What is the time complexity of this recursive function, and why?",
    "Is this authentication flow secure? Show how it could break.",
    "A test fails once in fifty runs. How would you track it down?",
]


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    return TextEmbedding(model_name=MODEL_NAME)


def _embed(texts: list[str]) -> np.ndarray:
    vectors = np.array(list(_model().embed(texts)))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@lru_cache(maxsize=1)
def _example_vectors() -> tuple[np.ndarray, np.ndarray]:
    return _embed(TEXT_EXAMPLES), _embed(REASONING_EXAMPLES)


def classify(prompt: str, has_image: bool = False) -> tuple[str, float]:
    """Return (capability, score).

    score is best "text" similarity minus best "reasoning" similarity.
    It is 0.0 when no comparison was made (image or error).
    """
    if has_image:
        return "vision", 0.0

    try:
        text_vecs, reasoning_vecs = _example_vectors()
        query = _embed([prompt])[0]
        score = float((text_vecs @ query).max() - (reasoning_vecs @ query).max())
    except Exception:
        logger.exception("Embedding failed; falling back to reasoning")
        return "reasoning", 0.0

    return ("text" if score >= MARGIN else "reasoning"), score