"""Tests for LexAI retrieval components."""

from __future__ import annotations

from embeddings.bm25_index import search as bm25_search
from retrieval.faiss_store import search as faiss_search
from retrieval.hybrid_retriever import hybrid_search
from retrieval.reranker import rerank


def test_bm25_search_returns_correct_number_of_results() -> None:
    """BM25 should return the requested number of results."""
    results = bm25_search("Section 420 IPC", top_k=3)
    assert len(results) == 3


def test_faiss_search_returns_scores_between_zero_and_one() -> None:
    """FAISS cosine scores should stay within a practical normalized range."""
    results = faiss_search("forged approval letter", top_k=3)
    assert results
    assert all(0.0 <= result["score"] <= 1.0 for result in results)


def test_hybrid_search_returns_deduplicated_results() -> None:
    """Hybrid search should not return duplicate chunk IDs."""
    results = hybrid_search("matrimonial FIR quashing", top_k=10)
    chunk_ids = [result["chunk_id"] for result in results]
    assert len(chunk_ids) == len(set(chunk_ids))


def test_reranker_output_is_sorted_descending() -> None:
    """Reranked results should be sorted by cross-encoder score descending."""
    candidates = hybrid_search("sedition public speech", top_k=8)
    results = rerank("sedition public speech", candidates, top_k=5)
    scores = [result["cross_encoder_score"] for result in results]
    assert scores == sorted(scores, reverse=True)
