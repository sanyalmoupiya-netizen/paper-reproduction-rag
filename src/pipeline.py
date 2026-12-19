"""End-to-end retrieve-then-generate pipeline."""
from __future__ import annotations

from src.generation import Generator
from src.indexing import DenseIndex


class RAGPipeline:
    def __init__(self, index: DenseIndex, generator: Generator):
        self.index = index
        self.generator = generator

    def answer(self, question: str, top_k: int = 5) -> dict:
        passages = self.index.search(question, top_k=top_k)
        answer = self.generator.answer(question, passages)
        return {"question": question, "answer": answer, "retrieved": passages}
