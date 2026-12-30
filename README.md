# Assignment 6 — RAG Retrieval Evaluation

A custom Retrieval-Augmented Generation (RAG) project with a reproducible retrieval evaluation. The original RAG pipeline is preserved; Assignment 6 adds a 20-question golden set, dense baseline evaluation, BM25 + Reciprocal Rank Fusion (RRF) hybrid retrieval, experiment logging, and an optional LLM faithfulness judge.

## DEMO SHORT VIDEO

https://www.loom.com/share/b992f9088a5f4026a94b106768c59d86

## Requirements
- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Google Gemini API key for answer generation and the optional LLM judge

## Setup

```powershell
uv sync
Copy-Item .env.example .env
# Add GEMINI_API_KEY to .env
```

The first evaluation run downloads `sentence-transformers/all-MiniLM-L6-v2` and builds a local vector cache. The `vector_store/` directory is intentionally excluded from Git.

## Verify the evaluation utilities

```powershell
uv run python -m unittest discover -s tests -v
```

The tests validate the golden set, stable chunk references, and both retrieval implementations without calling an external LLM.

## Run the assignment

### 1. Verify stable chunk IDs

```powershell
uv run chunks.py
```

Check that every `relevant_chunk_ids` entry in `golden.json` matches an ID printed by this command. The current 10 short source documents each produce one chunk with the default 800/150 settings.

### 2. Evaluate baseline and hybrid retrieval

```powershell
uv run eval_recall.py
```

The script prints Recall@5 for both versions, breakdowns by question type, and every miss. It also writes full per-question results to `eval_results.json`.

- **v0:** dense cosine-similarity retrieval, matching the existing project approach.
- **v1:** BM25 lexical retrieval fused with dense retrieval using Reciprocal Rank Fusion (RRF).

Recall@5 is calculated per question as the number of relevant chunk IDs found in the top five divided by the total number of relevant chunk IDs for that question. The overall score is the mean across all 20 questions. The evaluator does not apply the answer-generation similarity threshold, because threshold filtering would distort a top-five ranking metric.

### 3. Log both experiments

Run each command separately; each run performs a fresh evaluation and logs the selected version's metrics to `experiments.csv`.

```powershell
uv run log_run.py --version v0 --change "Baseline dense cosine retrieval"
uv run log_run.py --version v1 --change "Added BM25 lexical search and RRF fusion"
```

### 4. Optional Track B: LLM faithfulness judge

```powershell
uv run judge.py --version v1 --n 10
```

This generates `faithfulness_review.csv`. The judge score is a model-generated assessment, not ground truth. Manually inspect the answers and evidence, fill `judge_error_notes` for mistakes, and record `i_agree` as `yes` or `no`. Document three judge errors if the stretch goal is submitted.

### 5. Ask normal RAG questions

```powershell
uv run ask.py "What should be done before major WordPress updates?"
```

The original answer pipeline and its similarity threshold remain unchanged.

## Project structure

```text
data/                 Source knowledge-base documents
src/                   Original RAG pipeline modules
  loader.py
  chunker.py
  embedder.py
  retriever.py
  answerer.py
chunks.py              Print stable chunk IDs
golden.json            20 questions, answers, relevant IDs, question types
retrievers.py          v0 dense and v1 BM25 + RRF retrieval
eval_recall.py         Recall@K evaluation and miss analysis
llm.py                 Adapter to the existing cited answer generator
judge.py               Optional LLM faithfulness judge and CSV review
log_run.py             Append experiment metrics to experiments.csv
report.md              One-page report template
experiments.csv        Logged experiment runs
```

## Golden question types

The dataset includes five categories: `direct`, `paraphrase`, `keyword`, `multi_concept`, and `scenario`. Every question contains an expected answer and one or more relevant chunk IDs. Update the IDs if the source documents or chunking settings change.

## Report and submission

After running both versions, copy measured values into `report.md`. Include before/after Recall@5, the change made, a short analysis of misses, and limitations. Commit the evaluation code and golden dataset to GitHub. Do not commit `.env`, API keys, private documents, local vector caches, or generated judge output containing private content.

## Important limitations

The supplied knowledge base currently contains 10 short Markdown documents, each shorter than the default chunk size. Consequently, it creates one chunk per document. Recall scores from this small corpus are useful for the assignment demonstration but are not representative of a large production knowledge base. The golden labels should be reviewed by a human. Hybrid retrieval does not guarantee a higher score; inspect the printed misses rather than assuming improvement.

## Security

Keep API keys in `.env` only. The provided `.gitignore` excludes `.env`, virtual environments, Python cache files, and the vector cache. If a secret is ever committed, revoke it and clean the Git history.
