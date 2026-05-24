"""Prepare synthetic annotated legal NER data in spaCy DocBin format."""

from __future__ import annotations

import logging
import random
import sys
import json
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ner.entities import (
    BNS_SECTION,
    CASE_OUTCOME,
    COURT_NAME,
    DATE_JUDGEMENT,
    ENTITY_LABELS,
    IPC_SECTION,
    JUDGE_NAME,
    PARTY_PETITIONER,
    PARTY_RESPONDENT,
)

TRAIN_PATH = PROJECT_ROOT / "ner" / "train.spacy"
DEV_PATH = PROJECT_ROOT / "ner" / "dev.spacy"


def entity(text: str, value: str, label: str) -> tuple[int, int, str]:
    """Return a spaCy entity span tuple for the first occurrence of value."""
    start = text.index(value)
    return start, start + len(value), label


def make_examples() -> list[tuple[str, dict[str, list[tuple[int, int, str]]]]]:
    """Create 30 synthetic annotated Indian judgement sentences."""
    specs = [
        ("The High Court of Bombay convicted Arjun Mehta under Section 420 IPC.", [("High Court of Bombay", COURT_NAME), ("Arjun Mehta", PARTY_RESPONDENT), ("Section 420 IPC", IPC_SECTION), ("convicted", CASE_OUTCOME)]),
        ("Riya Sharma filed the petition before the High Court of Delhi on 4 August 2023.", [("Riya Sharma", PARTY_PETITIONER), ("High Court of Delhi", COURT_NAME), ("4 August 2023", DATE_JUDGEMENT)]),
        ("The Supreme Court of India dismissed the appeal against Kavita Nair.", [("Supreme Court of India", COURT_NAME), ("dismissed", CASE_OUTCOME), ("Kavita Nair", PARTY_RESPONDENT)]),
        ("Justice Meera Khanna held that Section 498A IPC arose from matrimonial allegations.", [("Justice Meera Khanna", JUDGE_NAME), ("Section 498A IPC", IPC_SECTION)]),
        ("The State of Maharashtra challenged the acquittal of Arjun Mehta.", [("State of Maharashtra", PARTY_PETITIONER), ("acquittal", CASE_OUTCOME), ("Arjun Mehta", PARTY_RESPONDENT)]),
        ("On 12 March 2024, Justice S. K. Rao upheld the conviction under Section 468 IPC.", [("12 March 2024", DATE_JUDGEMENT), ("Justice S. K. Rao", JUDGE_NAME), ("upheld", CASE_OUTCOME), ("Section 468 IPC", IPC_SECTION)]),
        ("The respondent cited Section 152 BNS before the Sessions Court at Pune.", [("Section 152 BNS", BNS_SECTION), ("Sessions Court at Pune", COURT_NAME)]),
        ("Union of India argued that Section 124A IPC protected national security.", [("Union of India", PARTY_PETITIONER), ("Section 124A IPC", IPC_SECTION)]),
        ("Kavita Nair was granted protection by Justice R. Nariman on 18 January 2025.", [("Kavita Nair", PARTY_RESPONDENT), ("Justice R. Nariman", JUDGE_NAME), ("18 January 2025", DATE_JUDGEMENT)]),
        ("The Court acquitted Mohan Lal of the charge under Section 302 IPC.", [("acquitted", CASE_OUTCOME), ("Mohan Lal", PARTY_RESPONDENT), ("Section 302 IPC", IPC_SECTION)]),
        ("Asha Verma appealed to the Rajasthan High Court against dismissal of her complaint.", [("Asha Verma", PARTY_PETITIONER), ("Rajasthan High Court", COURT_NAME), ("dismissal", CASE_OUTCOME)]),
        ("The State of Kerala relied on Section 153A IPC during arguments.", [("State of Kerala", PARTY_PETITIONER), ("Section 153A IPC", IPC_SECTION)]),
        ("Justice P. N. Desai recorded the judgement date as 9 May 2022.", [("Justice P. N. Desai", JUDGE_NAME), ("9 May 2022", DATE_JUDGEMENT)]),
        ("Bharat Traders was the respondent in proceedings under Section 406 IPC.", [("Bharat Traders", PARTY_RESPONDENT), ("Section 406 IPC", IPC_SECTION)]),
        ("The Madras High Court considered Section 103 BNS while refusing bail.", [("Madras High Court", COURT_NAME), ("Section 103 BNS", BNS_SECTION)]),
        ("Neha Kapoor sought quashing against State (NCT of Delhi).", [("Neha Kapoor", PARTY_PETITIONER), ("State (NCT of Delhi)", PARTY_RESPONDENT), ("quashing", CASE_OUTCOME)]),
        ("Justice A. M. Khan sentenced the accused under Section 471 IPC.", [("Justice A. M. Khan", JUDGE_NAME), ("sentenced", CASE_OUTCOME), ("Section 471 IPC", IPC_SECTION)]),
        ("On 21 July 2021, the Karnataka High Court restored the trial.", [("21 July 2021", DATE_JUDGEMENT), ("Karnataka High Court", COURT_NAME)]),
        ("The complainant named Priya Nair as petitioner and Raj Nair as respondent.", [("Priya Nair", PARTY_PETITIONER), ("Raj Nair", PARTY_RESPONDENT)]),
        ("Section 85 BNS was mentioned in the domestic cruelty complaint.", [("Section 85 BNS", BNS_SECTION)]),
        ("The appeal by State of Gujarat was allowed by the Gujarat High Court.", [("State of Gujarat", PARTY_PETITIONER), ("allowed", CASE_OUTCOME), ("Gujarat High Court", COURT_NAME)]),
        ("Justice Lata Menon convicted the respondent under Section 34 IPC.", [("Justice Lata Menon", JUDGE_NAME), ("convicted", CASE_OUTCOME), ("Section 34 IPC", IPC_SECTION)]),
        ("The judgement dated 3 February 2020 identified Rahul Bose as respondent.", [("3 February 2020", DATE_JUDGEMENT), ("Rahul Bose", PARTY_RESPONDENT)]),
        ("Section 316 BNS was invoked by the prosecution in the fraud case.", [("Section 316 BNS", BNS_SECTION)]),
        ("Meera Iyer petitioned the Calcutta High Court for anticipatory bail.", [("Meera Iyer", PARTY_PETITIONER), ("Calcutta High Court", COURT_NAME)]),
        ("The trial court order was set aside on 30 November 2024.", [("set aside", CASE_OUTCOME), ("30 November 2024", DATE_JUDGEMENT)]),
        ("Justice V. Ramaswamy noted that Section 506 IPC concerns criminal intimidation.", [("Justice V. Ramaswamy", JUDGE_NAME), ("Section 506 IPC", IPC_SECTION)]),
        ("Section 75 BNS was read with Section 354 IPC in the charge sheet.", [("Section 75 BNS", BNS_SECTION), ("Section 354 IPC", IPC_SECTION)]),
        ("The respondent Farhan Ali appeared before the Allahabad High Court.", [("Farhan Ali", PARTY_RESPONDENT), ("Allahabad High Court", COURT_NAME)]),
        ("Petitioner Sunita Rao obtained relief from Justice Dev Anand.", [("Sunita Rao", PARTY_PETITIONER), ("Justice Dev Anand", JUDGE_NAME)]),
    ]
    examples: list[tuple[str, dict[str, list[tuple[int, int, str]]]]] = []
    for text, values in specs:
        examples.append((text, {"entities": [entity(text, value, label) for value, label in values]}))
    return examples


def write_docbin(examples: list[tuple[str, dict[str, list[tuple[int, int, str]]]]], path: Path) -> None:
    """Convert examples to spaCy DocBin and save to disk, with a JSON fallback."""
    try:
        import spacy
        from spacy.tokens import DocBin

        nlp = spacy.blank("en")
        docbin = DocBin()
        for text, annotations in examples:
            doc = nlp.make_doc(text)
            spans = []
            for start, end, label in annotations["entities"]:
                span = doc.char_span(start, end, label=label, alignment_mode="contract")
                if span is None:
                    raise ValueError(f"Could not create span for {text[start:end]!r} in {text!r}")
                spans.append(span)
            doc.ents = spans
            docbin.add(doc)
        docbin.to_disk(path)
    except ImportError:
        LOGGER.warning("spaCy is not installed; writing JSON fallback data to %s.", path)
        path.write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare_data() -> Counter[str]:
    """Create train/dev DocBin files and return entity distribution."""
    examples = make_examples()
    random.Random(42).shuffle(examples)
    split = int(len(examples) * 0.8)
    train_examples = examples[:split]
    dev_examples = examples[split:]
    write_docbin(train_examples, TRAIN_PATH)
    write_docbin(dev_examples, DEV_PATH)
    distribution: Counter[str] = Counter()
    for _, entity_annotations in examples:
        distribution.update(label for _, _, label in entity_annotations["entities"])
    for label in ENTITY_LABELS:
        distribution.setdefault(label, 0)
    return distribution


def main() -> None:
    """Generate NER training data and print entity distribution."""
    distribution = prepare_data()
    print("Entity distribution:")
    for label, count in sorted(distribution.items()):
        print(f"{label}: {count}")


if __name__ == "__main__":
    main()
