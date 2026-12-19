# Retrieval-Augmented Generation (RAG)

An educational, end-to-end **retrieve-then-generate** implementation inspired by:

> Patrick Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.

- Paper: https://arxiv.org/abs/2005.11401
- This repository currently implements a compact dense-retrieval + sequence-to-sequence generation baseline. It is **not a faithful reproduction** of the paper's original DPR + BART architecture, latent-document training objective, or reported benchmark results. See [Scope and fidelity](#scope-and-fidelity).

## Pipeline

```text
JSONL documents
     |
     v
word-window chunking
     |
     v
Sentence-Transformers encoder ------> saved dense index
                                           |
Question --> same query encoder --> cosine top-k retrieval
                                           |
                                           v
                                retrieved evidence + question
                                           |
                                           v
                              FLAN-T5 sequence generator
                                           |
                                           v
                                      answer + sources
```

## Implemented

- Configurable document chunking with overlap.
- Dense passage embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Cosine-similarity top-k retrieval and ranked evidence scores.
- Local index persistence and reload.
- Retrieve-then-generate inference using `google/flan-t5-small`.
- Command-line interface and deterministic unit tests for retrieval, chunking, and metrics.\n- Retrieval Recall@k, MRR, and normalized exact-match metric utilities.
- GitHub Actions test workflow.

## Setup

Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/sanyalmoupiya-netizen/paper-reproduction-rag.git
cd paper-reproduction-rag

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first model run downloads the embedding model and generator from Hugging Face. A GPU is optional; CPU inference works but may be slower.

## Quick start

### 1. Build the local index

A tiny example corpus is provided for a smoke test:

```bash
python -m src.cli build --input data/example_corpus.jsonl --output artifacts/rag_index.pt
```

### 2. Ask a question

```bash
python -m src.cli ask --index artifacts/rag_index.pt --question "What is the difference between RAG-Sequence and RAG-Token?" --top-k 3
```

The output is JSON containing the question, generated answer, and retrieved passages with source labels and cosine scores.

### 3. Run tests

```bash
python -m pytest -q
```

The unit tests do not download model weights. They cover deterministic chunking, cosine retrieval, and metric calculations. The quick-start command does require model downloads.

## Input format

Provide a UTF-8 JSONL file with one object per line:

```json
{"source": "document-001", "text": "The document content goes here."}
{"source": "document-002", "text": "Another document goes here."}
```

The `text` field is required and must not be empty. `source` is optional and defaults to the line number. Chunk size and overlap are measured in whitespace-separated words, not model tokens:

```bash
python -m src.cli build --input path/to/corpus.jsonl --output artifacts/my_index.pt --chunk-size 180 --overlap 30
```

## Mathematics

For query (x) and passage (z), the dense retriever computes normalized embeddings (q(x)) and (d(z)). Its similarity score is:

[
s(x,z)=\frac{q(x)^T d(z)}{\|q(x)\|_2\|d(z)\|_2}
]

The implementation ranks passages by this cosine score and selects the top-(k).

The RAG paper defines a retriever distribution (p_\eta(z\mid x)) and generator distribution (p_\theta(y\mid x,z)). RAG-Sequence marginalizes a single latent passage for the full output sequence:

[
p(y\mid x)\approx\sum_{z\in\operatorname{top-}k(x)}
p_\eta(z\mid x)p_\theta(y\mid x,z)
]

RAG-Token performs the document marginalization separately at each generated token. The current code uses top-k retrieval followed by a single prompt containing the retrieved passages; it does **not** implement either paper-specific marginal likelihood objective.

## Repository structure

```text
.
├── data/
│   ├── README.md
│   └── example_corpus.jsonl
├── src/
│   ├── __init__.py
│   ├── cli.py
│   ├── generation.py
│   ├── indexing.py
│   ├── pipeline.py
│   └── retrieval.py
├── tests/
│   ├── test_indexing.py
│   └── test_retrieval.py
├── .github/workflows/tests.yml
├── requirements.txt
└── README.md
```

## Scope and fidelity

This is a working educational RAG baseline, not yet a paper-faithful reproduction. Specifically, it currently uses:

| Component | This repository | Original paper |
|---|---|---|
| Retriever | Sentence-Transformers MiniLM + cosine top-k | DPR |
| Generator | FLAN-T5-small | BART |
| Retrieval corpus | User-provided JSONL passages | Wikipedia index |
| Training | Frozen pretrained components; inference only | Jointly fine-tuned retriever/generator |
| RAG objective | Retrieved context concatenated into one prompt | RAG-Sequence and RAG-Token latent-document marginalization |

The original paper's results must not be attributed to this implementation. A faithful reproduction would additionally require the DPR encoders, compatible passage index, BART generator, paper-specific marginalization/training objective, and the original evaluation setup.

## Next research milestones

1. Reproduce DPR passage/query encoding and build a compatible index.
2. Add a BART generator and implement the RAG-Sequence and RAG-Token likelihood objectives.
3. Train or fine-tune on a documented knowledge-intensive QA dataset.
4. Evaluate retrieval (Recall@k / MRR) and generation (exact match / token F1) on fixed splits.
5. Compare against a generator-only baseline and report seeds, hyperparameters, hardware, runtime, and limitations.

## References

- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*: https://arxiv.org/abs/2005.11401
- Sentence-Transformers: https://www.sbert.net/
- Hugging Face Transformers: https://huggingface.co/docs/transformers
