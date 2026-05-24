"""Generate dense semantic embeddings for LexAI legal chunks."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import tracemalloc
import sys
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np
from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tracking import wandb_logger

CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks" / "chunks.json"
EMBEDDINGS_PATH = PROJECT_ROOT / "embeddings" / "chunk_embeddings.npy"
METADATA_PATH = PROJECT_ROOT / "embeddings" / "chunk_metadata.json"
PRIMARY_MODEL = "nlpaueb/legal-bert-base-uncased"
FALLBACK_MODEL = "all-MiniLM-L6-v2"
BATCH_SIZE = 32


class Embedder(Protocol):
    """Protocol for embedding backends."""

    model_name: str

    def encode(self, texts: list[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
        """Encode texts into a dense matrix."""


class SentenceTransformerEmbedder:
    """SentenceTransformers embedding backend."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
        """Encode texts using SentenceTransformers."""
        return np.asarray(
            self.model.encode(texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True),
            dtype=np.float32,
        )


class HashingEmbedder:
    """Deterministic local embedding fallback for offline development."""

    model_name = "local-hashing-embedding"

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def encode(self, texts: list[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
        """Encode texts using hashed token counts normalized to unit length."""
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimension
                vectors[row, index] += 1.0
            norm = np.linalg.norm(vectors[row])
            if norm > 0:
                vectors[row] /= norm
        return vectors


@lru_cache(maxsize=1)
def load_embedder() -> Embedder:
    """Load Legal-BERT embeddings, then MiniLM, then a deterministic local fallback."""
    for model_name in (PRIMARY_MODEL, FALLBACK_MODEL):
        try:
            LOGGER.info("Loading embedding model %s", model_name)
            return SentenceTransformerEmbedder(model_name)
        except Exception as exc:  # noqa: BLE001 - model loading may fail offline.
            LOGGER.warning("Could not load %s: %s", model_name, exc)
    LOGGER.warning("Using deterministic hashing embeddings for degraded offline mode.")
    return HashingEmbedder()


def load_chunks(chunks_path: Path = CHUNKS_PATH) -> list[dict[str, str]]:
    """Load chunk records from JSON."""
    return json.loads(chunks_path.read_text(encoding="utf-8"))


def embed_chunks(batch_size: int = BATCH_SIZE) -> tuple[np.ndarray, list[dict[str, str]]]:
    """Embed all chunks and persist embeddings plus metadata."""
    chunks = load_chunks()
    texts = [chunk["text"] for chunk in chunks]
    embedder = load_embedder()
    wandb_logger.init_run(
        config={"model_name": embedder.model_name, "chunk_count": len(chunks), "batch_size": batch_size},
        run_name="dense_embeddings",
    )
    tracemalloc.start()
    start_time = time.perf_counter()
    batch_vectors: list[np.ndarray] = []
    batch_times: list[float] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch_start = time.perf_counter()
        vectors = embedder.encode(batch, batch_size=batch_size)
        batch_elapsed = time.perf_counter() - batch_start
        batch_times.append(batch_elapsed)
        batch_vectors.append(vectors)
        wandb_logger.log_metrics({"batch_index": start // batch_size, "time_per_batch_seconds": batch_elapsed})
    embeddings = np.vstack(batch_vectors).astype(np.float32) if batch_vectors else np.empty((0, 0), dtype=np.float32)
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_time = time.perf_counter() - start_time
    metadata = [
        {
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "text": chunk["text"],
            "source": chunk["source"],
        }
        for chunk in chunks
    ]
    np.save(EMBEDDINGS_PATH, embeddings)
    METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    config = {
        "model_name": embedder.model_name,
        "chunk_count": len(chunks),
        "embedding_dimension": int(embeddings.shape[1]) if embeddings.size else 0,
        "batch_size": batch_size,
    }
    wandb_logger.log_metrics(
        {
            "total_embedding_time_seconds": total_time,
            "average_batch_time_seconds": float(np.mean(batch_times)) if batch_times else 0.0,
            "peak_memory_mb": peak_memory / (1024 * 1024),
            "embedding_dimension": config["embedding_dimension"],
            "chunk_count": len(chunks),
        }
    )
    wandb_logger.log_artifact(EMBEDDINGS_PATH, name="chunk_embeddings", type="embeddings")
    wandb_logger.log_artifact(METADATA_PATH, name="chunk_metadata", type="metadata")
    wandb_logger.finish()
    return embeddings, metadata


def main() -> None:
    """Run dense embedding generation and print the matrix shape."""
    embeddings, _ = embed_chunks()
    print(f"Embedding matrix shape: {embeddings.shape}")


if __name__ == "__main__":
    main()
