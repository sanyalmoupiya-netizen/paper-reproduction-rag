# Qualitative results and error analysis

## Run configuration

- Dataset: SQuAD (`rajpurkar/squad`)
- Seed: 42
- Indexed corpus: first 2,500 unique contexts from the SQuAD training split
- Passage chunks: 2,917 (180 words, 30-word overlap)
- Evaluation: first 100 answerable validation examples
- Retriever: `sentence-transformers/all-MiniLM-L6-v2`, cosine top-5
- Generator: `google/flan-t5-small`
- Device: CUDA
- Evaluation-loop runtime: 18.03 seconds (does not include model download / initialization)

## Aggregate observations

- RAG exact match: **5/100 (5%)**
- No-retrieval exact match: **4/100 (4%)**
- Difference: **+1 percentage point**, equivalent to one additional exact match.
- Retrieval-labelled examples: **0/100**.
- Recall@5 and MRR: **not computable** for this run.

The 2,500-context subset did not contain any of the 100 validation gold contexts. Therefore the notebook correctly left retrieval metrics as null rather than reporting misleading zeros. This is a corpus-coverage problem in the evaluation design, not proof that the retriever never retrieves relevant evidence.

## Representative failure cases

The first four evaluated questions concerned Super Bowl 50:

| Question | Gold answer | RAG output | Observation |
|---|---|---|---|
| Which NFL team represented the AFC at Super Bowl 50? | Denver Broncos | New York Giants | Retrieved a passage about New York NFL teams and MetLife Stadium, which hosted Super Bowl XLVIII. |
| Which NFL team represented the NFC at Super Bowl 50? | Carolina Panthers | New York Giants | Retrieved Super Bowl-related but irrelevant passages. |
| Where did Super Bowl 50 take place? | Santa Clara, California / Levi's Stadium | MetLife Stadium | Confused Super Bowl XLVIII venue with Super Bowl 50 venue. |
| Which NFL team won Super Bowl 50? | Denver Broncos | New York Giants | Retrieved football-related context without the answer evidence. |

The generator-only baseline also produced poor outputs (for example, "nfl nfl" and "Super Bowl 50"). These examples reveal that topical similarity is not sufficient for evidence retrieval and that the small generator can produce unsupported answers.

## What can and cannot be concluded

1. The notebook successfully executed the end-to-end pipeline: corpus loading, chunking, embedding, dense retrieval, generation, metric calculation, and artifact export.
2. On this small 100-example slice, RAG exact match was 5%, compared with 4% without retrieval.
3. The one-example difference is too small to support a robust claim that retrieval improves answer quality.
4. Retrieval Recall@5 and MRR cannot be assessed because the evaluation gold passages were absent from the indexed corpus subset.
5. The results are not comparable to the original RAG paper.

## Recommended next experiment

Build a retrieval corpus with explicit passage IDs and a documented evidence mapping for every validation question. Ensure gold evidence passages are available to the retriever as part of the general corpus (without exposing answer annotations), then compute Recall@k and MRR over a non-empty labelled set. Consider a broader corpus than the first 2,500 training contexts. After fixing retrieval coverage, rerun generation and compare against the generator-only baseline across multiple seeds.

**Research fidelity reminder:** this experiment uses MiniLM + FLAN-T5-small and prompt concatenation. It does not implement DPR, BART, or the RAG-Sequence / RAG-Token marginal-likelihood training objective.
