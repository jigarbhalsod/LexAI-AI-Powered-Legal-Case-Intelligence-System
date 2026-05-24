"""Build and search a FAISS dense vector index for legal chunks."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embeddings.embed_chunks import EMBEDDINGS_PATH, METADATA_PATH, embed_chunks, load_embedder

INDEX_PATH = PROJECT_ROOT / "faiss_index" / "legal_chunks.index"


class NumpyInnerProductIndex:
    """Small FAISS-compatible fallback for local environments without faiss."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.vectors = np.empty((0, dimension), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        """Return the number of indexed vectors."""
        return int(self.vectors.shape[0])

    def add(self, vectors: np.ndarray) -> None:
        """Add vectors to the in-memory index."""
        self.vectors = np.vstack([self.vectors, vectors.astype(np.float32)])

    def search(self, queries: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        """Search by inner product."""
        scores = queries @ self.vectors.T
        order = np.argsort(-scores, axis=1)[:, :top_k]
        sorted_scores = np.take_along_axis(scores, order, axis=1)
        return sorted_scores.astype(np.float32), order.astype(np.int64)


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2 normalize vectors for cosine similarity via inner product."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


def _load_faiss_module() -> Any | None:
    """Load faiss if installed."""
    try:
        import faiss

        return faiss
    except ImportError:
        LOGGER.warning("faiss is unavailable; using NumPy search fallback.")
        return None


def _ensure_embedding_files() -> None:
    """Generate embeddings if the expected files are missing."""
    if not EMBEDDINGS_PATH.exists() or not METADATA_PATH.exists():
        embed_chunks()


def build_index(
    embeddings_path: Path = EMBEDDINGS_PATH,
    metadata_path: Path = METADATA_PATH,
    index_path: Path = INDEX_PATH,
) -> Any:
    """Build and persist a normalized FAISS IndexFlatIP."""
    _ensure_embedding_files()
    embeddings = normalize_vectors(np.load(embeddings_path).astype(np.float32))
    faiss = _load_faiss_module()
    index = faiss.IndexFlatIP(embeddings.shape[1]) if faiss else NumpyInnerProductIndex(embeddings.shape[1])
    index.add(embeddings)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    if faiss:
        faiss.write_index(index, str(index_path))
    else:
        np.save(index_path.with_suffix(".npy"), embeddings)
    metadata_path.read_text(encoding="utf-8")
    return index


def load_index(index_path: Path = INDEX_PATH) -> Any:
    """Load a persisted FAISS index, building it first if needed."""
    faiss = _load_faiss_module()
    if faiss:
        if not index_path.exists():
            return build_index(index_path=index_path)
        return faiss.read_index(str(index_path))
    numpy_path = index_path.with_suffix(".npy")
    if not numpy_path.exists():
        return build_index(index_path=index_path)
    vectors = np.load(numpy_path).astype(np.float32)
    index = NumpyInnerProductIndex(vectors.shape[1])
    index.add(vectors)
    return index


def get_index_size(index_path: Path = INDEX_PATH) -> int:
    """Return the number of indexed vectors."""
    return int(load_index(index_path).ntotal)


def search(query_text: str, top_k: int = 10) -> list[dict[str, Any]]:
    """Embed a query, search the FAISS index, and return top-k chunks."""
    _ensure_embedding_files()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    index = load_index()
    embedder = load_embedder()
    query_embedding = normalize_vectors(embedder.encode([query_text]).astype(np.float32))
    scores, indices = index.search(query_embedding, min(top_k, len(metadata)))
    results: list[dict[str, Any]] = []
    for score, index_id in zip(scores[0], indices[0], strict=False):
        if index_id < 0:
            continue
        chunk = metadata[int(index_id)]
        results.append(
            {
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "text": chunk["text"],
                "score": float(score),
            }
        )
    return results


def main() -> None:
    """Build the FAISS index and print sample search results."""
    build_index()
    print(f"Indexed vectors: {get_index_size()}")
    queries = [
        "forged housing society bank documents",
        "dowry cruelty settlement quashing",
        "protected political speech sedition",
    ]
    for query in queries:
        print(f"\nQuery: {query}")
        for result in search(query, top_k=3):
            print(f"- {result['chunk_id']} ({result['score']:.4f}): {result['text'][:120]}...")


if __name__ == "__main__":
    main()
