"""Document chunking, dense encoding, and a lightweight local vector index."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch
from sentence_transformers import SentenceTransformer

from src.retrieval import retrieve


def chunk_text(text: str, chunk_size: int = 180, overlap: int = 30) -> list[str]:
    """Split text into word-window chunks with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), step)]


def load_documents(path: str | Path) -> list[dict[str, str]]:
    """Load a JSONL file containing objects with a non-empty 'text' field."""
    documents = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            text = str(item.get("text", "")).strip()
            if not text:
                raise ValueError(f"missing non-empty 'text' at line {line_number}")
            documents.append({"text": text, "source": str(item.get("source", f"line-{line_number}"))})
    if not documents:
        raise ValueError("input file contains no documents")
    return documents


class DenseIndex:
    """A small in-memory cosine index persisted as a PyTorch file."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.encoder = SentenceTransformer(model_name)
        self.texts: list[str] = []
        self.sources: list[str] = []
        self.embeddings: torch.Tensor | None = None

    def build(self, documents: Iterable[dict[str, str]], chunk_size: int = 180, overlap: int = 30) -> None:
        chunks, sources = [], []
        for document in documents:
            pieces = chunk_text(document["text"], chunk_size, overlap)
            chunks.extend(pieces)
            sources.extend([document.get("source", "unknown")] * len(pieces))
        if not chunks:
            raise ValueError("no text chunks were produced")
        vectors = self.encoder.encode(chunks, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=True)
        self.texts, self.sources, self.embeddings = chunks, sources, vectors.cpu().float()

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if self.embeddings is None or not self.texts:
            raise RuntimeError("index is empty; build or load an index first")
        if not query.strip():
            raise ValueError("query must not be empty")
        query_vector = self.encoder.encode([query], convert_to_tensor=True, normalize_embeddings=True).cpu()
        results = retrieve(query_vector[0], self.embeddings, self.texts, min(top_k, len(self.texts)))
        for result in results:
            result["source"] = self.sources[result["index"]]
        return results

    def save(self, path: str | Path) -> None:
        if self.embeddings is None:
            raise RuntimeError("cannot save an empty index")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_name": self.model_name, "texts": self.texts, "sources": self.sources,
                    "embeddings": self.embeddings}, destination)

    @classmethod
    def load(cls, path: str | Path) -> "DenseIndex":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        instance = cls.__new__(cls)
        instance.model_name = payload["model_name"]
        instance.encoder = SentenceTransformer(instance.model_name)
        instance.texts = payload["texts"]
        instance.sources = payload["sources"]
        instance.embeddings = payload["embeddings"].float()
        if len(instance.texts) != len(instance.sources) or len(instance.texts) != instance.embeddings.shape[0]:
            raise ValueError("corrupt index: text, source, and embedding counts differ")
        return instance
