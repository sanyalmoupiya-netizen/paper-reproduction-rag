import pytest
import torch

from src.retrieval import retrieve


def test_retrieval_returns_most_similar_document_first():
    query = torch.tensor([1.0, 0.0])
    docs = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.8, 0.2]])
    texts = ["orthogonal", "exact match", "close match"]
    results = retrieve(query, docs, texts, top_k=2)
    assert results[0]["text"] == "exact match"
    assert results[1]["text"] == "close match"
    assert results[0]["score"] >= results[1]["score"]


def test_top_k_one_returns_one_result():
    query = torch.tensor([1.0, 0.0])
    docs = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    assert len(retrieve(query, docs, ["a", "b"], top_k=1)) == 1


@pytest.mark.parametrize("top_k", [0, -1, 3])
def test_invalid_top_k_raises(top_k):
    query = torch.tensor([1.0, 0.0])
    docs = torch.eye(2)
    with pytest.raises(ValueError):
        retrieve(query, docs, ["a", "b"], top_k=top_k)


def test_mismatched_document_count_raises():
    with pytest.raises(ValueError):
        retrieve(torch.tensor([1.0, 0.0]), torch.eye(2), ["only one"], top_k=1)
