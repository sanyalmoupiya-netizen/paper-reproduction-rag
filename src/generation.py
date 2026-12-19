"""Pretrained sequence-to-sequence answer generation conditioned on retrieved passages."""
from __future__ import annotations

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class Generator:
    def __init__(self, model_name: str = "google/flan-t5-small", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def answer(self, question: str, passages: list[dict], max_new_tokens: int = 128) -> str:
        if not question.strip():
            raise ValueError("question must not be empty")
        context = "\n\n".join(
            f"[{i + 1}] ({item.get('source', 'unknown')}) {item['text']}"
            for i, item in enumerate(passages)
        ) or "No external passages were provided."
        prompt = (
            "Answer the question using the context when relevant. "
            "If the context does not contain the answer, say that the evidence is insufficient. "
            "Do not invent citations.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
