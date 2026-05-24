"""Chunk processed legal judgements while preserving source metadata."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from statistics import mean
from typing import Any

from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"
CHUNKS_PATH = CHUNKS_DIR / "chunks.json"


class FallbackRecursiveCharacterTextSplitter:
    """Small fallback splitter used only when LangChain is not installed."""

    def __init__(self, chunk_size: int, chunk_overlap: int, separators: list[str]) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    def split_text(self, text: str) -> list[str]:
        """Split text into overlapping character windows at separator boundaries."""
        chunks: list[str] = []
        start = 0
        text = text.strip()
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            split_at = end
            for separator in self.separators:
                candidate = text.rfind(separator, start, end)
                if candidate > start + self.chunk_size // 2:
                    split_at = candidate + len(separator)
                    break
            chunk = text[start:split_at].strip()
            if chunk:
                chunks.append(chunk)
            if split_at >= len(text):
                break
            start = max(0, split_at - self.chunk_overlap)
        return chunks


def get_text_splitter() -> Any:
    """Create the configured recursive legal document text splitter."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter
        except ImportError:
            LOGGER.warning("LangChain splitter unavailable; using fallback splitter.")
            return FallbackRecursiveCharacterTextSplitter(
                chunk_size=512,
                chunk_overlap=64,
                separators=["\n\n", "\n", ". ", " "],
            )
    return RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=64,
        separators=["\n\n", "\n", ". ", " "],
    )


def load_processed_documents(processed_dir: Path = PROCESSED_DIR) -> list[dict[str, Any]]:
    """Load processed JSON documents from disk."""
    documents: list[dict[str, Any]] = []
    for path in sorted(processed_dir.glob("*.json")):
        documents.append(json.loads(path.read_text(encoding="utf-8")))
    return documents


def chunk_documents(
    processed_dir: Path = PROCESSED_DIR,
    chunks_path: Path = CHUNKS_PATH,
) -> dict[str, Any]:
    """Chunk all processed documents and write a single JSON chunk corpus."""
    splitter = get_text_splitter()
    documents = load_processed_documents(processed_dir)
    chunks: list[dict[str, Any]] = []
    chunks_per_document: dict[str, int] = {}
    for document in documents:
        doc_chunks = splitter.split_text(document["text"])
        chunks_per_document[document["doc_id"]] = len(doc_chunks)
        for index, text in enumerate(doc_chunks):
            chunks.append(
                {
                    "chunk_id": f"{document['doc_id']}_chunk_{index}",
                    "text": text,
                    "doc_id": document["doc_id"],
                    "source": document["source"],
                    "chunk_index": index,
                }
            )
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    lengths = [len(chunk["text"]) for chunk in chunks]
    return {
        "total_chunks": len(chunks),
        "average_chunk_length": round(mean(lengths), 2) if lengths else 0,
        "chunks_per_document": chunks_per_document,
    }


def main() -> None:
    """Run chunking and print a concise summary."""
    summary = chunk_documents()
    print(f"Total chunks created: {summary['total_chunks']}")
    print(f"Average chunk length: {summary['average_chunk_length']}")
    print(f"Chunks per document: {summary['chunks_per_document']}")


if __name__ == "__main__":
    main()
