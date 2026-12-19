import pytest

from src.metrics import exact_match, mean_reciprocal_rank, normalize_answer, retrieval_recall_at_k


def test_normalize_answer_removes_articles_punctuation_and_case():
    assert normalize_answer("The Answer, is A CAT!") == "answer is cat"


def test_exact_match_uses_normalized_text():
    assert exact_match("The Eiffel Tower!", "eiffel tower") == 1.0
    assert exact_match("Paris", "London") == 0.0


def test_retrieval_recall_at_k():
    ranked = ["source-a", "source-b", "source-c"]
    assert retrieval_recall_at_k(ranked, {"source-c"}, 2) == 0.0
    assert retrieval_recall_at_k(ranked, {"source-c"}, 3) == 1.0


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank(["a", "b", "c"], {"b", "c"}) == 0.5
    assert mean_reciprocal_rank(["a"], {"z"}) == 0.0


@pytest.mark.parametrize("k", [0, -1])
def test_recall_rejects_invalid_k(k):
    with pytest.raises(ValueError):
        retrieval_recall_at_k(["a"], {"a"}, k)
