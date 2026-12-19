"""Small, transparent metrics for retrieval and short-answer QA evaluation."""
from __future__ import annotations

import re
import string


def normalize_answer(text: str) -> str:
    """Lowercase, remove punctuation/articles, and normalize whitespace."""
    text = text.lower()
    text = "".join(char for char in text if char not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(reference))


def retrieval_recall_at_k(retrieved_sources: list[str], relevant_sources: set[str], k: int) -> float:
    """Return 1 if any relevant source occurs in the first k retrieved items, else 0."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant_sources:
        raise ValueError("relevant_sources must not be empty")
    return float(bool(set(retrieved_sources[:k]) & relevant_sources))


def mean_reciprocal_rank(retrieved_sources: list[str], relevant_sources: set[str]) -> float:
    """Reciprocal rank of the first relevant retrieved source; zero if absent."""
    if not relevant_sources:
        raise ValueError("relevant_sources must not be empty")
    for rank, source in enumerate(retrieved_sources, start=1):
        if source in relevant_sources:
            return 1.0 / rank
    return 0.0
