# Retrieval-Augmented Generation (RAG)

A dense retrieval reference and planned end-to-end RAG reproduction.

**Paper:** Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020.  
https://arxiv.org/abs/2005.11401

## Research question
Does retrieving external passages and conditioning a pretrained generator on them improve knowledge-intensive question answering?

## Mathematics
The retriever estimates (p_\eta(z|x)), and the generator estimates (p_\theta(y|x,z)). RAG marginalizes over top-k retrieved passages:
`p(y|x)=\sum_{z\in top-k}p_\eta(z|x)p_\theta(y|x,z)`.
RAG-Sequence marginalizes a passage for the whole output sequence; RAG-Token marginalizes retrieved passages separately at each output token.

The current retrieval module uses cosine similarity between normalized query and document embeddings.

## Repository status
- [x] Dense cosine-similarity retrieval
- [x] Ranked evidence with scores
- [x] Tests for ranking, top-k and invalid inputs
- [ ] Document chunking and embedding/index construction
- [ ] Pretrained generator integration
- [ ] Parametric-only vs RAG QA evaluation
- [ ] Reproduction report

## Setup and tests
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Reproduce retrieval checks
The deterministic tests use small hand-built embedding vectors, so they run without downloading a model or dataset. They verify that cosine similarity ranks the exact-match vector above a close match and an orthogonal vector, and validate top-k boundaries and document/embedding count consistency.

## Next experimental protocol
1. Build a fixed corpus from a documented QA dataset's training contexts.
2. Split contexts into passages with a documented chunk size and overlap.
3. Encode passages and questions using the same frozen embedding model.
4. Retrieve top-1, top-3 and top-5 passages.
5. Generate answers with a fixed pretrained sequence-to-sequence model, both with and without retrieved context.
6. Report Recall@k, MRR, exact match/F1, answer faithfulness and latency.

This repository currently implements retrieval only. It does not yet reproduce the original paper's DPR retriever, BART generator, latent-document training objective or published results.

## Citation
Lewis et al. (2020), NeurIPS. https://arxiv.org/abs/2005.11401
