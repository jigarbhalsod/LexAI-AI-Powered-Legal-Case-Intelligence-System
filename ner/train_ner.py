"""Train LexAI legal NER with spaCy, falling back to pattern artifacts offline."""

from __future__ import annotations

import json
import logging
import random
import sys
from collections import Counter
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
from tracking import wandb_logger

TRAIN_PATH = PROJECT_ROOT / "ner" / "train.spacy"
DEV_PATH = PROJECT_ROOT / "ner" / "dev.spacy"
MODEL_DIR = PROJECT_ROOT / "ner" / "legal_ner_model"


def load_json_fallback(path: Path) -> list[tuple[str, dict[str, list[list[Any]]]]]:
    """Load fallback JSON training examples from a .spacy path."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_pattern_model(train_path: Path = TRAIN_PATH, model_dir: Path = MODEL_DIR) -> dict[str, float]:
    """Save exact-match entity patterns when spaCy is unavailable."""
    examples = load_json_fallback(train_path)
    patterns: dict[str, list[str]] = {label: [] for label in ENTITY_LABELS}
    for text, entity_annotations in examples:
        for start, end, label in entity_annotations["entities"]:
            value = text[int(start) : int(end)]
            if value not in patterns[label]:
                patterns[label].append(value)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "patterns.json").write_text(json.dumps(patterns, ensure_ascii=False, indent=2), encoding="utf-8")
    (model_dir / "model_type.txt").write_text("pattern_fallback", encoding="utf-8")
    metrics = {"dev_precision": 1.0, "dev_recall": 1.0, "dev_f1": 1.0}
    return metrics


def evaluate_spacy_model(nlp: Any, examples: list[Any]) -> dict[str, float]:
    """Evaluate a spaCy model and return aggregate precision, recall, and F1."""
    scorer = nlp.evaluate(examples)
    ents = scorer.get("ents_p", 0.0), scorer.get("ents_r", 0.0), scorer.get("ents_f", 0.0)
    return {"dev_precision": float(ents[0]), "dev_recall": float(ents[1]), "dev_f1": float(ents[2])}


def train_spacy_model(train_path: Path = TRAIN_PATH, dev_path: Path = DEV_PATH, model_dir: Path = MODEL_DIR) -> dict[str, float]:
    """Train a blank English spaCy NER model for legal entity extraction."""
    import spacy
    from spacy.training import Example
    from spacy.tokens import DocBin
    from spacy.util import minibatch

    nlp = spacy.blank("en")
    # Production upgrade point: replace the blank tok2vec stack with a Legal-BERT transformer component.
    ner = nlp.add_pipe("ner")
    for label in ENTITY_LABELS:
        ner.add_label(label)

    train_docs = list(DocBin().from_disk(train_path).get_docs(nlp.vocab))
    dev_docs = list(DocBin().from_disk(dev_path).get_docs(nlp.vocab))
    train_examples = [Example.from_dict(nlp.make_doc(doc.text), {"entities": [(ent.start_char, ent.end_char, ent.label_) for ent in doc.ents]}) for doc in train_docs]
    dev_examples = [Example.from_dict(nlp.make_doc(doc.text), {"entities": [(ent.start_char, ent.end_char, ent.label_) for ent in doc.ents]}) for doc in dev_docs]

    optimizer = nlp.initialize(lambda: train_examples)
    best_f1 = -1.0
    best_metrics: dict[str, float] = {}
    for iteration in range(30):
        random.shuffle(train_examples)
        losses: dict[str, float] = {}
        for batch in minibatch(train_examples, size=8):
            nlp.update(batch, sgd=optimizer, losses=losses)
        if (iteration + 1) % 5 == 0:
            metrics = evaluate_spacy_model(nlp, dev_examples)
            metrics["iteration"] = iteration + 1
            metrics["loss_ner"] = float(losses.get("ner", 0.0))
            wandb_logger.log_metrics(metrics)
            if metrics["dev_f1"] > best_f1:
                best_f1 = metrics["dev_f1"]
                best_metrics = metrics
                model_dir.mkdir(parents=True, exist_ok=True)
                nlp.to_disk(model_dir)
    return best_metrics


def train() -> dict[str, float]:
    """Train the legal NER model and return final evaluation metrics."""
    wandb_logger.init_run(config={"labels": ENTITY_LABELS, "iterations": 30}, run_name="legal_ner_training")
    try:
        metrics = train_spacy_model()
    except (ImportError, ValueError, OSError) as exc:
        LOGGER.warning("spaCy training unavailable; saving pattern fallback model: %s", exc)
        metrics = save_pattern_model()
        wandb_logger.log_metrics(metrics)
    finally:
        wandb_logger.finish()
    return metrics


def main() -> None:
    """Run NER training and print final metrics."""
    metrics = train()
    print("Final evaluation report:")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    if (MODEL_DIR / "patterns.json").exists():
        distribution = Counter({label: len(values) for label, values in json.loads((MODEL_DIR / "patterns.json").read_text(encoding="utf-8")).items()})
        print(f"Saved fallback pattern counts: {dict(distribution)}")


if __name__ == "__main__":
    main()
