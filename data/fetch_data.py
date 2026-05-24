"""Ingest raw Indian court judgements and save cleaned JSON documents."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@dataclass(frozen=True)
class ParsedDocument:
    """Container for raw parsed document content."""

    doc_id: str
    raw_text: str
    source: str
    page_count: int | None


def extract_pdf_text(path: Path) -> ParsedDocument:
    """Extract text page by page from a PDF using PyMuPDF."""
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required for PDF ingestion. Install pymupdf.") from exc

    with fitz.open(path) as document:
        pages = [page.get_text("text") for page in document]
        return ParsedDocument(
            doc_id=path.stem,
            raw_text="\n".join(pages),
            source=str(path),
            page_count=document.page_count,
        )


def extract_text_file(path: Path) -> ParsedDocument:
    """Load a raw text judgement from disk."""
    return ParsedDocument(
        doc_id=path.stem,
        raw_text=path.read_text(encoding="utf-8"),
        source=str(path),
        page_count=None,
    )


def _looks_like_header_or_footer(line: str, total_lines: int) -> bool:
    """Return True when a line is probably a repetitive page marker."""
    stripped = line.strip()
    if not stripped:
        return False
    if re.fullmatch(r"(page\s*)?\d+\s*(of\s*\d+)?", stripped, flags=re.IGNORECASE):
        return True
    if len(stripped) <= 4 and any(char.isdigit() for char in stripped):
        return True
    return total_lines > 40 and len(stripped) < 18 and stripped.isupper()


def clean_text(text: str) -> str:
    """Normalize unicode, remove likely page furniture, and collapse whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    lines = normalized.splitlines()
    cleaned_lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in lines
        if not _looks_like_header_or_footer(line, len(lines))
    ]
    joined = "\n".join(line for line in cleaned_lines if line)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    joined = re.sub(r"[ \t]{2,}", " ", joined)
    return joined.strip()


def parse_raw_documents(raw_dir: Path = RAW_DIR) -> tuple[list[ParsedDocument], list[tuple[str, str]]]:
    """Parse all supported raw documents and collect failures."""
    documents: list[ParsedDocument] = []
    failures: list[tuple[str, str]] = []
    for path in sorted(raw_dir.glob("*")):
        if path.suffix.lower() not in {".pdf", ".txt"}:
            continue
        try:
            parser = extract_pdf_text if path.suffix.lower() == ".pdf" else extract_text_file
            documents.append(parser(path))
        except Exception as exc:  # noqa: BLE001 - failures are reported in the ingestion summary.
            LOGGER.exception("Failed to parse %s", path)
            failures.append((str(path), str(exc)))
    return documents, failures


def save_processed_document(document: ParsedDocument, processed_dir: Path = PROCESSED_DIR) -> Path:
    """Save one cleaned document as JSON."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "doc_id": document.doc_id,
        "text": clean_text(document.raw_text),
        "source": document.source,
        "page_count": document.page_count,
    }
    output_path = processed_dir / f"{document.doc_id}.json"
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def ingest_documents(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Ingest all raw documents and return a processing summary."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    documents, failures = parse_raw_documents(raw_dir)
    lengths: list[int] = []
    for document in documents:
        output_path = save_processed_document(document, processed_dir)
        processed = json.loads(output_path.read_text(encoding="utf-8"))
        lengths.append(len(processed["text"]))
    return {
        "total_documents": len(documents),
        "average_document_length": round(mean(lengths), 2) if lengths else 0,
        "failed_parses": failures,
    }


def main() -> None:
    """Run ingestion and print a concise processing summary."""
    summary = ingest_documents()
    print(f"Total documents processed: {summary['total_documents']}")
    print(f"Average document length: {summary['average_document_length']}")
    print(f"Failed parses: {summary['failed_parses']}")


if __name__ == "__main__":
    main()
