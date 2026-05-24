"""Build and query a BM25 sparse index over legal document chunks."""

from __future__ import annotations

import json
import logging
import math
import pickle
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks" / "chunks.json"
BM25_PATH = PROJECT_ROOT / "faiss_index" / "bm25.pkl"


class SimpleBM25Okapi:
    """Small BM25 implementation used when rank-bm25 is unavailable."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.doc_lengths = [len(document) for document in corpus]
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        self.doc_freqs: list[dict[str, int]] = []
        self.idf: dict[str, float] = {}
        self._initialize()

    def _initialize(self) -> None:
        """Compute document frequencies and IDF values."""
        frequencies: dict[str, int] = {}
        for document in self.corpus:
            doc_counts: dict[str, int] = {}
            for token in document:
                doc_counts[token] = doc_counts.get(token, 0) + 1
            self.doc_freqs.append(doc_counts)
            for token in doc_counts:
                frequencies[token] = frequencies.get(token, 0) + 1
        corpus_size = len(self.corpus)
        self.idf = {
            token: math.log(1 + (corpus_size - freq + 0.5) / (freq + 0.5))
            for token, freq in frequencies.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        """Score every document for the provided tokenized query."""
        scores: list[float] = []
        for index, doc_counts in enumerate(self.doc_freqs):
            score = 0.0
            doc_length = self.doc_lengths[index] or 1
            for token in query_tokens:
                term_frequency = doc_counts.get(token, 0)
                if term_frequency == 0:
                    continue
                idf = self.idf.get(token, 0.0)
                denominator = term_frequency + self.k1 * (1 - self.b + self.b * doc_length / (self.avgdl or 1))
                score += idf * term_frequency * (self.k1 + 1) / denominator
            scores.append(score)
        return scores


def tokenize(text: str) -> list[str]:
    """Tokenize text with lowercase whitespace and punctuation splitting."""
    return [token for token in re.split(r"[\W_]+", text.lower()) if token]


def load_chunks(chunks_path: Path = CHUNKS_PATH) -> list[dict[str, Any]]:
    """Load chunk metadata from JSON."""
    return json.loads(chunks_path.read_text(encoding="utf-8"))


def create_bm25(corpus: list[list[str]]) -> Any:
    """Create a BM25 index using rank-bm25 when installed."""
    try:
        from rank_bm25 import BM25Okapi

        return BM25Okapi(corpus)
    except ImportError:
        LOGGER.warning("rank-bm25 unavailable; using local BM25 fallback.")
        return SimpleBM25Okapi(corpus)


def build_index(chunks_path: Path = CHUNKS_PATH, output_path: Path = BM25_PATH) -> dict[str, Any]:
    """Build and persist the BM25 index with its chunk list."""
    chunks = load_chunks(chunks_path)
    tokenized_corpus = [tokenize(chunk["text"]) for chunk in chunks]
    bm25 = create_bm25(tokenized_corpus)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"bm25": bm25, "chunks": chunks, "tokenized_corpus": tokenized_corpus}
    with output_path.open("wb") as file:
        pickle.dump(payload, file)
    return payload


def load_index(index_path: Path = BM25_PATH) -> dict[str, Any]:
    """Load a persisted BM25 index, building it first if missing."""
    if not index_path.exists():
        return build_index(output_path=index_path)
    try:
        with index_path.open("rb") as file:
            return pickle.load(file)
    except (AttributeError, ModuleNotFoundError, pickle.UnpicklingError) as exc:
        LOGGER.warning("BM25 pickle is incompatible; rebuilding index: %s", exc)
        return build_index(output_path=index_path)


def search(query: str, top_k: int = 10, index_path: Path = BM25_PATH) -> list[dict[str, Any]]:
    """Search BM25 and return top-k legal chunks."""
    payload = load_index(index_path)
    bm25 = payload["bm25"]
    chunks = payload["chunks"]
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:top_k]
    return [
        {
            "chunk_id": chunks[index]["chunk_id"],
            "doc_id": chunks[index]["doc_id"],
            "text": chunks[index]["text"],
            "score": float(score),
        }
        for index, score in ranked
    ]


def main() -> None:
    """Build the BM25 index and print sample legal query results."""
    build_index()
    queries = [
        "Section 420 IPC forged approval letter",
        "498A matrimonial settlement FIR quashing",
        "Section 124A sedition public order speech",
    ]
    for query in queries:
        print(f"\nQuery: {query}")
        for result in search(query, top_k=3):
            print(f"- {result['chunk_id']} ({result['score']:.4f}): {result['text'][:120]}...")


if __name__ == "__main__":
    main()
