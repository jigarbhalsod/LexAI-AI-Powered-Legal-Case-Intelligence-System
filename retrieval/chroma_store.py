"""Build and search a persistent ChromaDB legal chunk collection."""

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
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embeddings.embed_chunks import EMBEDDINGS_PATH, METADATA_PATH, embed_chunks, load_embedder
from retrieval.faiss_store import normalize_vectors

CHROMA_PATH = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "legal_chunks"


def _ensure_embedding_files() -> None:
    """Generate embeddings and metadata if missing."""
    if not EMBEDDINGS_PATH.exists() or not METADATA_PATH.exists():
        embed_chunks()


def get_client(path: Path = CHROMA_PATH) -> Any:
    """Create a persistent ChromaDB client."""
    import chromadb
    from chromadb.config import Settings

    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def get_collection() -> Any:
    """Get or create the legal chunk collection with cosine distance."""
    client = get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def build_store(batch_size: int = 100) -> Any:
    """Populate ChromaDB with chunk embeddings, IDs, documents, and metadata."""
    _ensure_embedding_files()
    embeddings = normalize_vectors(np.load(EMBEDDINGS_PATH).astype(np.float32))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    collection = get_collection()
    existing_ids = set(collection.get(include=[])["ids"])
    for start in range(0, len(metadata), batch_size):
        batch = metadata[start : start + batch_size]
        batch_embeddings = embeddings[start : start + batch_size].tolist()
        ids = [chunk["chunk_id"] for chunk in batch]
        if all(chunk_id in existing_ids for chunk_id in ids):
            continue
        collection.upsert(
            ids=ids,
            embeddings=batch_embeddings,
            documents=[chunk["text"] for chunk in batch],
            metadatas=[{"doc_id": chunk["doc_id"], "source": chunk["source"]} for chunk in batch],
        )
    return collection


def search(query_text: str, top_k: int = 10) -> list[dict[str, Any]]:
    """Search ChromaDB by query text and return legal chunks."""
    collection = build_store()
    embedder = load_embedder()
    query_embedding = normalize_vectors(embedder.encode([query_text]).astype(np.float32))[0].tolist()
    raw = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    results: list[dict[str, Any]] = []
    for chunk_id, document, metadata, distance in zip(
        raw["ids"][0],
        raw["documents"][0],
        raw["metadatas"][0],
        raw["distances"][0],
        strict=False,
    ):
        results.append(
            {
                "chunk_id": chunk_id,
                "doc_id": metadata["doc_id"],
                "text": document,
                "score": float(1 - distance),
            }
        )
    return results


def delete_collection() -> None:
    """Delete the ChromaDB legal chunk collection."""
    client = get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception as exc:  # noqa: BLE001 - deletion should be idempotent for scripts.
        LOGGER.info("Collection %s was not deleted: %s", COLLECTION_NAME, exc)


def get_count() -> int:
    """Return the number of chunks stored in ChromaDB."""
    return int(get_collection().count())


def get_by_doc_id(doc_id: str) -> list[dict[str, Any]]:
    """Retrieve all chunks belonging to a single document ID."""
    collection = build_store()
    raw = collection.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
    return [
        {
            "chunk_id": chunk_id,
            "doc_id": metadata["doc_id"],
            "text": document,
            "score": 1.0,
        }
        for chunk_id, document, metadata in zip(raw["ids"], raw["documents"], raw["metadatas"], strict=False)
    ]


def main() -> None:
    """Build the ChromaDB store and print sample query results."""
    build_store()
    print(f"Stored chunks: {get_count()}")
    queries = [
        "forged approval letter bank",
        "matrimonial FIR quashing settlement",
        "sedition speech public order",
    ]
    for query in queries:
        print(f"\nQuery: {query}")
        for result in search(query, top_k=3):
            print(f"- {result['chunk_id']} ({result['score']:.4f}): {result['text'][:120]}...")


if __name__ == "__main__":
    main()
