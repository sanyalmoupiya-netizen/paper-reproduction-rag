"""Dense cosine-similarity retrieval component for a RAG pipeline."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def retrieve(query_embedding: torch.Tensor,
             document_embeddings: torch.Tensor,
             documents: list[str],
             top_k: int = 5) -> list[dict]:
    """Return ranked documents with cosine scores.

    query_embedding: [D] or [1, D]
    document_embeddings: [N, D]
    """
    if query_embedding.ndim == 1:
        query_embedding = query_embedding.unsqueeze(0)
    if query_embedding.ndim != 2 or query_embedding.shape[0] != 1:
        raise ValueError("query_embedding must have shape [D] or [1, D]")
    if document_embeddings.ndim != 2:
        raise ValueError("document_embeddings must have shape [N, D]")
    if document_embeddings.shape[0] != len(documents):
        raise ValueError("one document string is required per embedding")
    if document_embeddings.shape[0] == 0:
        raise ValueError("at least one document is required")
    if query_embedding.shape[-1] != document_embeddings.shape[-1]:
        raise ValueError("query and document embedding dimensions must match")
    if query_embedding.device != document_embeddings.device:
        raise ValueError("query and document embeddings must be on the same device")
    if not 1 <= top_k <= len(documents):
        raise ValueError("top_k must be between 1 and number of documents")

    q = F.normalize(query_embedding.float(), p=2, dim=-1)
    d = F.normalize(document_embeddings.float(), p=2, dim=-1)
    scores = (q @ d.T).squeeze(0)
    values, indices = torch.topk(scores, k=top_k)

    return [
        {
            "rank": rank + 1,
            "index": int(index.item()),
            "score": float(score.item()),
            "text": documents[int(index.item())],
        }
        for rank, (score, index) in enumerate(zip(values, indices))
    ]
