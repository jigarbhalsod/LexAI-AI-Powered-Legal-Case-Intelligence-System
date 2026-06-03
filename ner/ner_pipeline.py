"""Inference pipeline for extracting legal entities from text and chunks."""

from __future__ import annotations

import json
import logging
import re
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

from ner.entities import ENTITY_LABELS
from ner.train_ner import MODEL_DIR, train

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks" / "chunks.json"


class PatternNER:
    """Run exact-match pattern fallback inference for legal NER.

    Args:
        patterns: Mapping of entity labels to known string values.

    Returns:
        A pattern-based extractor for legal entity labels.
    """

    def __init__(self, patterns: dict[str, list[str]]) -> None:
        """Initialize the pattern NER fallback.

        Args:
            patterns: Mapping of entity labels to known string values.

        Returns:
            None.
        """
        self.patterns = patterns

    def extract(self, text: str) -> dict[str, list[str]]:
        """Extract known pattern values from text.

        Args:
            text: Input judgement text or chunk text.

        Returns:
            Entity values grouped by supported label.
        """
        grouped = empty_entity_dict()
        for label, values in self.patterns.items():
            for value in values:
                if re.search(rf"\b{re.escape(value)}\b", text, flags=re.IGNORECASE):
                    grouped[label].append(value)
        return grouped


def empty_entity_dict() -> dict[str, list[str]]:
    """Create an empty entity dictionary containing every supported label.

    Args:
        None.

    Returns:
        Mapping from each supported entity label to an empty list.
    """
    return {label: [] for label in ENTITY_LABELS}


def _ensure_model() -> None:
    """Train or create a fallback model if no model artifact exists.

    Args:
        None.

    Returns:
        None.
    """
    if not MODEL_DIR.exists():
        train()


def load_pipeline() -> Any:
    """Load a spaCy model or the pattern fallback model.

    Args:
        None.

    Returns:
        A spaCy NER pipeline or ``PatternNER`` fallback extractor.
    """
    _ensure_model()
    patterns_path = MODEL_DIR / "patterns.json"
    if patterns_path.exists():
        return PatternNER(json.loads(patterns_path.read_text(encoding="utf-8")))
    try:
        import spacy

        return spacy.load(MODEL_DIR)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Could not load spaCy model; recreating fallback model: %s", exc)
        train()
        return PatternNER(json.loads(patterns_path.read_text(encoding="utf-8")))


def _dedupe(grouped: dict[str, list[str]]) -> dict[str, list[str]]:
    """Deduplicate entities while preserving insertion order.

    Args:
        grouped: Entity values grouped by label.

    Returns:
        Entity values grouped by label with duplicates removed.
    """
    return {label: list(dict.fromkeys(values)) for label, values in grouped.items()}


def extract_entities(text: str) -> dict[str, list[str]]:
    """Extract legal entities from text and group them by label.

    Args:
        text: Judgement text or retrieved chunk text to process.

    Returns:
        Extracted IPC/BNS sections, parties, outcomes, and related labels.
    """
    grouped = empty_entity_dict()
    if not text:
        return grouped
    pipeline = load_pipeline()
    if isinstance(pipeline, PatternNER):
        return _dedupe(pipeline.extract(text))
    doc = pipeline(text)
    for ent in doc.ents:
        grouped.setdefault(ent.label_, []).append(ent.text)
    return _dedupe(grouped)


def extract_from_chunks(chunks: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Extract and aggregate unique legal entities across chunk dictionaries.

    Args:
        chunks: Chunk dictionaries containing a ``text`` field.

    Returns:
        Aggregated entity values grouped by supported label.
    """
    grouped = empty_entity_dict()
    for chunk in chunks:
        entities = extract_entities(chunk.get("text", ""))
        for label, values in entities.items():
            grouped.setdefault(label, []).extend(values)
    return _dedupe(grouped)


def main() -> None:
    """Run NER over the sample processed judgements and print entities.

    Args:
        None.

    Returns:
        None.
    """
    for path in sorted(PROCESSED_DIR.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        print(f"\n{document['doc_id']}")
        entities = extract_entities(document["text"])
        for label, values in entities.items():
            if values:
                print(f"{label}: {values}")


if __name__ == "__main__":
    main()
