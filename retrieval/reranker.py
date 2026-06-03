"""Cross-encoder reranking for hybrid retrieval candidates."""

from __future__ import annotations

import logging
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retrieval.hybrid_retriever import hybrid_search

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankerModel(Protocol):
    """Define the interface expected from reranking model implementations.

    Args:
        None.

    Returns:
        A protocol type for objects that score query-document pairs.
    """

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score query-document pairs.

        Args:
            pairs: Query and candidate-text pairs to score.

        Returns:
            Relevance scores aligned with the input pair order.
        """


class CrossEncoderModel:
    """Wrap a SentenceTransformers cross-encoder reranking backend.

    Args:
        model_name: SentenceTransformers model identifier to load.

    Returns:
        A cross-encoder model wrapper for relevance scoring.
    """

    def __init__(self, model_name: str = RERANKER_MODEL) -> None:
        """Initialize the cross-encoder model.

        Args:
            model_name: SentenceTransformers model identifier to load.

        Returns:
            None.
        """
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Predict relevance scores for query-document pairs.

        Args:
            pairs: Query and candidate-text pairs to score.

        Returns:
            Floating-point relevance scores aligned with the input pair order.
        """
        scores = self.model.predict(pairs)
        return [float(score) for score in scores]


class LexicalOverlapReranker:
    """Provide a local fallback reranker based on query-token overlap.

    Args:
        None.

    Returns:
        A lightweight reranker usable when the cross-encoder is unavailable.
    """

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score pairs by normalized lexical overlap.

        Args:
            pairs: Query and candidate-text pairs to score.

        Returns:
            Overlap-based relevance scores aligned with the input pair order.
        """
        scores: list[float] = []
        for query, text in pairs:
            query_terms = set(re.findall(r"\w+", query.lower()))
            text_terms = set(re.findall(r"\w+", text.lower()))
            if not query_terms:
                scores.append(0.0)
            else:
                scores.append(len(query_terms & text_terms) / len(query_terms))
        return scores


@lru_cache(maxsize=1)
def load_reranker() -> RerankerModel:
    """Load the cross-encoder model with a graceful local fallback.

    Args:
        None.

    Returns:
        A reranker model implementation that can score query-document pairs.
    """
    try:
        LOGGER.info("Loading reranker model %s", RERANKER_MODEL)
        return CrossEncoderModel()
    except Exception as exc:  # noqa: BLE001 - reranking should degrade cleanly offline.
        LOGGER.warning("Could not load cross-encoder reranker; using lexical fallback: %s", exc)
        return LexicalOverlapReranker()


def rerank(query: str, candidates: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
    """Rerank hybrid retrieval candidates with cross-encoder relevance scores.

    Args:
        query: User query used to score candidate relevance.
        candidates: Hybrid retrieval candidate dictionaries containing text and metadata.
        top_k: Number of reranked candidates to return.

    Returns:
        Candidate dictionaries sorted by cross-encoder score.
    """
    if not candidates:
        return []
    model = load_reranker()
    pairs = [(query, candidate["text"]) for candidate in candidates]
    scores = model.predict(pairs)
    reranked = [
        {**candidate, "cross_encoder_score": float(score)}
        for candidate, score in zip(candidates, scores, strict=False)
    ]
    return sorted(reranked, key=lambda result: result["cross_encoder_score"], reverse=True)[:top_k]


def main() -> None:
    """Show retrieval order before and after reranking for a test query.

    Args:
        None.

    Returns:
        None.
    """
    query = "What happened in the case about sedition and protected public speech?"
    candidates = hybrid_search(query, top_k=8)
    print("Before reranking:")
    for candidate in candidates:
        print(f"- {candidate['chunk_id']} ({candidate['score']:.4f})")
    print("\nAfter reranking:")
    for candidate in rerank(query, candidates, top_k=5):
        print(f"- {candidate['chunk_id']} ({candidate['cross_encoder_score']:.4f})")


if __name__ == "__main__":
    main()
