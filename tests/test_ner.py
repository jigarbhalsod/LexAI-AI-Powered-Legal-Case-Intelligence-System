"""Tests for LexAI NER components."""

from __future__ import annotations

from ner.entities import ENTITY_LABELS
from ner.ner_pipeline import extract_entities


def test_ner_pipeline_returns_all_entity_keys() -> None:
    """NER extraction should always return every supported entity key."""
    entities = extract_entities("Arjun Mehta was convicted under Section 468 IPC.")
    assert set(entities) == set(ENTITY_LABELS)


def test_known_sentence_returns_correct_entity() -> None:
    """A known pattern sentence should extract the expected entity."""
    entities = extract_entities("Justice S. K. Rao upheld the conviction under Section 468 IPC.")
    assert "Section 468 IPC" in entities["IPC_SECTION"]


def test_empty_string_input_does_not_raise() -> None:
    """Empty text should return empty entity lists without raising."""
    entities = extract_entities("")
    assert set(entities) == set(ENTITY_LABELS)
    assert all(values == [] for values in entities.values())
