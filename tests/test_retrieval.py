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
