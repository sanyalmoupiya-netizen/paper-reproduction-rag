# Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks

A modular retrieval reference for reproducing the core RAG idea: retrieve relevant external passages, then condition a generator on them.

**Paper:** Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020.  
**Paper:** https://arxiv.org/abs/2005.11401

## Research question
How much does access to retrieved evidence improve a pretrained generator on knowledge-intensive questions?

## Repository status
- [x] Dense vector retrieval reference
- [ ] Corpus ingestion and embedding model
- [ ] Generator integration
- [ ] Evaluation against parametric-only baseline
- [ ] Retrieval recall and answer-quality analysis

## Setup
```bash
python -m venv .venv
pip install -r requirements.txt
```

## Core implementation
`src/retrieval.py` accepts a matrix of document embeddings and a query embedding, normalizes them, computes cosine similarity, and returns the top-k passages. The next experiment should connect this retriever to a pretrained generator and evaluate on a fixed QA benchmark.

## Reproduction protocol
Freeze the corpus, chunking policy, embedding model, generator checkpoint and evaluation split. Compare (1) generator without retrieval and (2) generator with top-k retrieved passages. Report Recall@k, answer exact match/F1 where appropriate, and a manual factuality audit.

This repository currently contains the retrieval component, not a full reproduction of the original RAG architecture or results.

## Citation
Lewis et al. (2020), NeurIPS. https://arxiv.org/abs/2005.11401
