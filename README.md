# Retrieval-Augmented Generation (RAG)

An educational, end-to-end **retrieve-then-generate** baseline inspired by:

> Patrick Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.

- **Paper:** https://arxiv.org/abs/2005.11401
- **Colab experiment:** [Open the executed notebook](https://colab.research.google.com/github/sanyalmoupiya-netizen/paper-reproduction-rag/blob/main/notebooks/RAG_Reproduction.ipynb)
- **Experiment results:** [metrics](results/metrics.json) · [qualitative analysis](results/qualitative_analysis.md)

> **Important scope note:** this repository is an educational dense-retrieval + sequence-to-sequence generation baseline. It is **not a faithful reproduction** of the paper's DPR + BART architecture, latent-document training objective, or benchmark results. No results from the original paper are claimed here.

## Pipeline

```text
JSONL / SQuAD documents
        |
        v
word-window chunking with overlap
        |
        v
MiniLM passage embeddings (L2 normalized)
        |
        v
cosine-similarity top-k retrieval
        |
        v
question + retrieved passages
        |
        v
FLAN-T5-small answer generation
        |
        v
answer + ranked evidence
```

## Implemented

- Configurable document chunking with overlap.
- Dense passage embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Cosine-similarity top-k retrieval and ranked evidence scores.
- Local index persistence and reload.
- Retrieve-then-generate inference using `google/flan-t5-small`.
- Command-line interface for building an index and asking questions.
- Retrieval Recall@k, MRR, and normalized exact-match metric utilities.
- Unit tests and GitHub Actions workflow.
- Reproducible Colab experiment on SQuAD with a generator-only baseline and qualitative inspection.

## Experiment results

The committed Colab run used seed 42, 2,500 unique training contexts, 2,917 passage chunks, 100 SQuAD validation questions, top-k = 5, MiniLM embeddings, and FLAN-T5-small on a CUDA GPU.

| Metric | Observed result |
|---|---:|
| RAG exact match | 0.05 (5/100) |
| No-retrieval exact match | 0.04 (4/100) |
| Absolute EM difference | +0.01 |
| Retrieval-labelled evaluation examples | 0/100 |
| Retrieval Recall@5 | Not available |
| Retrieval MRR | Not available |
| Evaluation loop runtime | 18.03 seconds |

**Interpretation:** the observed exact-match difference is small (one additional exact match) and is not evidence of a reliable improvement. More importantly, the retrieval metrics are unavailable because none of the validation gold contexts occurred in the limited 2,500-context training-corpus subset. The qualitative examples also show retrieval of semantically related but incorrect Super Bowl passages and incorrect generated answers. This run therefore demonstrates an end-to-end pipeline and exposes meaningful failure modes; it does **not** demonstrate that retrieval improves QA quality.

See [results/qualitative_analysis.md](results/qualitative_analysis.md) for concrete examples and caveats. The complete cell outputs and configuration are preserved in the [executed Colab notebook](notebooks/RAG_Reproduction.ipynb).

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

The first model run downloads model weights from Hugging Face. A GPU is optional; CPU inference works but may be slower.

## Quick start

Build an index from the example JSONL corpus:

```bash
python -m src.cli build --input data/example_corpus.jsonl --output artifacts/rag_index.pt
```

Ask a question:

```bash
python -m src.cli ask --index artifacts/rag_index.pt --question "What is the difference between RAG-Sequence and RAG-Token?" --top-k 3
```

Run unit tests:

```bash
python -m pytest -q
```

The unit tests do not download model weights. The quick-start commands do require model downloads.

## Input format

Use a UTF-8 JSONL file with one object per line:

```json
{"source": "document-001", "text": "The document content goes here."}
{"source": "document-002", "text": "Another document goes here."}
```

The `text` field is required and must not be empty. `source` is optional and defaults to the line number. Chunk size and overlap are measured in whitespace-separated words, not model tokens.

## Mathematics

For a query (x) and passage (z), the dense retriever computes query and passage embeddings (q(x)) and (d(z)). Cosine similarity is:

[
s(x,z)=\frac{q(x)^T d(z)}{\|q(x)\|_2\,\|d(z)\|_2}
]

The current implementation ranks passages by this score and selects the top-(k).

The original RAG paper defines a retriever distribution (p_\eta(z\mid x)) and generator distribution (p_\theta(y\mid x,z)). RAG-Sequence marginalizes one latent passage for the full output sequence:

[
p(y\mid x)\approx\sum_{z\in\operatorname{top-}k(x)}
p_\eta(z\mid x)p_\theta(y\mid x,z)
]

RAG-Token performs document marginalization separately at each generated token. This repository does **not** implement either paper-specific marginal likelihood objective: it concatenates retrieved passages into one generator prompt.

## Repository structure

```text
.
├── .github/workflows/tests.yml
├── data/
│   ├── README.md
│   └── example_corpus.jsonl
├── notebooks/
│   └── RAG_Reproduction.ipynb
├── results/
│   ├── metrics.json
│   └── qualitative_analysis.md
├── src/
│   ├── __init__.py
│   ├── cli.py
│   ├── generation.py
│   ├── indexing.py
│   ├── metrics.py
│   ├── pipeline.py
│   └── retrieval.py
├── tests/
│   ├── test_indexing.py
│   ├── test_metrics.py
│   └── test_retrieval.py
└── requirements.txt
```

## Scope and fidelity

| Component | This repository | Original paper |
|---|---|---|
| Retriever | Sentence-Transformers MiniLM + cosine top-k | DPR |
| Generator | FLAN-T5-small | BART |
| Retrieval corpus | Small SQuAD context subset / user-provided JSONL | Wikipedia passage index |
| Training | Frozen pretrained components; inference only | Jointly fine-tuned retriever and generator |
| RAG objective | Retrieved context concatenated into one prompt | RAG-Sequence and RAG-Token latent-document marginalization |

The original paper's scores must not be attributed to this implementation. A faithful reproduction would require DPR encoders, a compatible passage index, BART, the paper-specific marginalization and training objective, and the original evaluation protocol.

## Next milestones

1. Improve the retrieval evaluation protocol with a corpus that contains the validation evidence passages and report coverage explicitly.
2. Add answer-span-aware or passage-ID ground-truth labels and evaluate Recall@k / MRR on a non-empty labelled set.
3. Compare stronger generator and retriever baselines; inspect failures and context truncation.
4. For a paper-faithful reproduction, implement DPR, BART, RAG-Sequence / RAG-Token marginal likelihood training, and the original benchmark setup.
5. Run multiple seeds and report mean ± standard deviation, hardware, runtime, and hyperparameters.

## References

- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*: https://arxiv.org/abs/2005.11401
- Sentence-Transformers: https://www.sbert.net/
- Hugging Face Transformers: https://huggingface.co/docs/transformers
