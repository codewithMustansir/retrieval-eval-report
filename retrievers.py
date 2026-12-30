#to support retrieval evaluation, implement vector search, BM25 search, and hybrid search with reciprocal rank fusion
from __future__ import annotations
import math
import re
from collections import Counter
import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)

#function to retrieve top-k most similar chunks based on cosine similarity
def _ranked(chunks, scores, top_k):
    order = sorted(range(len(chunks)), key=lambda i: (-float(scores[i]), chunks[i]["chunk_id"]))[:top_k]
    out = []
    for i in order:
        row = dict(chunks[i])
        row["score"] = float(scores[i])
        out.append(row)
    return out


def vector_search(query_vector: np.ndarray, chunks: list[dict], vectors: np.ndarray, top_k: int = 5) -> list[dict]:
    """v0: cosine ranking; vectors are expected to be normalized."""
    if top_k <= 0:
        return []
    if not chunks or vectors.size == 0:
        return []
    q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or vectors.shape[1] != q.shape[0]:
        raise ValueError("Chunk/vector dimensions do not match")
    scores = vectors @ q
    return _ranked(chunks, scores, top_k)

def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]

def bm25_search(query: str, chunks: list[dict], top_k: int = 10, k1: float = 1.5, b: float = 0.75) -> list[dict]:
    """Small dependency-free BM25 implementation over the chunk collection."""
    if top_k <= 0 or not chunks:
        return []
    docs = [_tokens(c["text"]) for c in chunks]
    q_terms = _tokens(query)
    if not q_terms:
        return []
    n = len(docs)
    avgdl = sum(map(len, docs)) / max(n, 1)
    df = Counter(term for doc in docs for term in set(doc))
    scores = []
    for doc in docs:
        tf = Counter(doc)
        dl = len(doc)
        score = 0.0
        for term in q_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1 - b + b * dl / max(avgdl, 1e-9))
            score += idf * (freq * (k1 + 1) / denom)
        scores.append(score)
    return _ranked(chunks, scores, min(top_k, n))

def hybrid_search(query: str, query_vector: np.ndarray, chunks: list[dict], vectors: np.ndarray,
                  top_k: int = 5, candidate_k: int = 10, rrf_k: int = 60) -> list[dict]:
    """v1: reciprocal-rank fusion of dense and BM25 rankings."""
    if top_k <= 0:
        return []
    dense = vector_search(query_vector, chunks, vectors, candidate_k)
    lexical = bm25_search(query, chunks, candidate_k)
    fused = {}
    by_id = {}
    for ranking in (dense, lexical):
        for rank, item in enumerate(ranking, start=1):
            cid = item["chunk_id"]
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            by_id[cid] = item
    ordered = sorted(fused, key=lambda cid: (-fused[cid], cid))[:top_k]
    result = []
    for cid in ordered:
        row = dict(by_id[cid])
        row["score"] = fused[cid]
        result.append(row)
    return result
