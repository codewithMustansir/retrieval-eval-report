# Assignment 6 — Retrieval Evaluation Report

**Objective:** Compare the existing dense-vector retriever (v0) with hybrid retrieval (v1) on 20 manually labelled questions, using Recall@5.

## Dataset and method

- **Knowledge base:** 10 Markdown documents in `data/`.
- **Chunking:** 800 characters, 150-character overlap; the current documents produce 10 chunks (one per document).
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`.
- **Golden set:** 20 questions across five types: direct, paraphrase, keyword, multi-concept, and scenario. Each question includes an expected answer and relevant chunk ID(s).
- **Metric:** Per-question Recall@5 = relevant chunk IDs found in the top five / total relevant chunk IDs. Overall Recall@5 is the mean across the 20 questions.
- **v0:** Dense cosine-similarity retrieval.
- **v1:** BM25 lexical retrieval fused with dense retrieval using Reciprocal Rank Fusion (RRF).

## Results — fill from the actual evaluation run

| Retriever | Recall@5 | Change |
|---|---:|---:|
| v0 — dense vectors | **[enter measured result]** | Baseline |
| v1 — BM25 + RRF | **[enter measured result]** | **[enter percentage-point change]** |

Do not estimate these values. Run `uv run eval_recall.py`; it prints both scores, per-question-type results, and every miss. The full per-question output is saved to `eval_results.json`.

## What changed

The baseline uses the project's existing dense embeddings and cosine ranking. The hybrid version adds a lightweight BM25 keyword retriever and combines its ranking with the dense ranking using RRF. The answer-generation pipeline and its similarity threshold are unchanged. Evaluation retrieves the top five without applying the answer-generation threshold so that Recall@5 measures ranking consistently.

## Error Analysis and LLM Judge Results

Both retrieval approaches achieved 100% Recall@5 (20/20 questions), with no retrieval misses. Hybrid BM25 + dense retrieval did not improve recall over the dense baseline on this small dataset.

The LLM judge evaluated 20 generated answers. Sixteen received 5/5, while four (q06, q13, q16 and q19) received 1/5 because the answer generator returned "I don't know" despite relevant evidence being retrieved.

These cases indicate an answer-generation or evidence-utilization failure rather than a retrieval failure. They are incomplete answers, not necessarily hallucinations.

**Limitations:** The dataset contains only 10 documents and 10 chunks, making the perfect Recall@5 result easier to achieve than on a larger corpus. The LLM judge is also imperfect: its scoring may conflate answer completeness with factual faithfulness. Further testing on a larger dataset is necessary.

## Limitations

The corpus is small (10 documents and 10 chunks), so results are a controlled assignment demonstration rather than evidence of production-scale performance. Each current document fits within one chunk, limiting the evaluation of chunk-boundary effects. Golden labels should be manually checked against the source documents.

## Reproduction

```powershell
uv sync
uv run chunks.py
uv run eval_recall.py
uv run log_run.py --version v0 --change "Baseline dense cosine retrieval"
uv run log_run.py --version v1 --change "Added BM25 + RRF hybrid retrieval"
```
