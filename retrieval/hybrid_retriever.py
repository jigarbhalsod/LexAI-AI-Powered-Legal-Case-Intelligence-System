"""Hybrid BM25 and dense retrieval with score fusion."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embeddings import bm25_index
from retrieval import faiss_store


def min_max_normalize(results: list[dict[str, Any]]) -> dict[str, float]:
    """Normalize retrieval scores to the [0, 1] range keyed by chunk ID.

    Args:
        results: Retrieval result dictionaries containing ``chunk_id`` and ``score`` fields.

    Returns:
        A mapping from chunk ID to normalized floating-point score.
    """
    if not results:
        return {}
    scores = [float(result["score"]) for result in results]
    minimum = min(scores)
    maximum = max(scores)
    if maximum == minimum:
        return {result["chunk_id"]: 1.0 for result in results}
    return {result["chunk_id"]: (float(result["score"]) - minimum) / (maximum - minimum) for result in results}


def hybrid_search(query: str, top_k: int = 10, alpha: float = 0.5) -> list[dict[str, Any]]:
    """Fuse BM25 and dense FAISS results with configurable alpha weighting.

    Args:
        query: Legal search query to retrieve against the sparse and dense indexes.
        top_k: Number of fused candidates to return.
        alpha: Weight assigned to dense scores, where ``1 - alpha`` weights BM25 scores.

    Returns:
        Ranked candidate dictionaries with fused, BM25, and dense scores.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0")
    bm25_results = bm25_index.search(query, top_k=20)
    dense_results = faiss_store.search(query, top_k=20)
    bm25_scores = min_max_normalize(bm25_results)
    dense_scores = min_max_normalize(dense_results)
    candidates: dict[str, dict[str, Any]] = {}
    for result in [*bm25_results, *dense_results]:
        chunk_id = result["chunk_id"]
        fused_score = alpha * dense_scores.get(chunk_id, 0.0) + (1 - alpha) * bm25_scores.get(chunk_id, 0.0)
        candidate = {**result, "score": float(fused_score), "bm25_score": bm25_scores.get(chunk_id, 0.0), "dense_score": dense_scores.get(chunk_id, 0.0)}
        if chunk_id not in candidates or candidate["score"] > candidates[chunk_id]["score"]:
            candidates[chunk_id] = candidate
    return sorted(candidates.values(), key=lambda result: result["score"], reverse=True)[:top_k]


def main() -> None:
    """Compare BM25-only, dense-only, and hybrid results for a legal query.

    Args:
        None.

    Returns:
        None.
    """
    query = "Section 420 IPC forged bank approval letter"
    print(f"Query: {query}")
    print("\nBM25-only")
    for result in bm25_index.search(query, top_k=3):
        print(f"- {result['chunk_id']} ({result['score']:.4f})")
    print("\nDense-only")
    for result in faiss_store.search(query, top_k=3):
        print(f"- {result['chunk_id']} ({result['score']:.4f})")
    print("\nHybrid")
    for result in hybrid_search(query, top_k=3, alpha=0.5):
        print(f"- {result['chunk_id']} ({result['score']:.4f})")


if __name__ == "__main__":
    main()
