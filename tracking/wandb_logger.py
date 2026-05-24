"""Graceful Weights and Biases logging helpers for LexAI."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

_RUN: Any | None = None


def init_run(
    config: dict[str, Any] | None = None,
    run_name: str | None = None,
    project: str = "lexai",
) -> Any | None:
    """Initialize a W&B run when an API key is available."""
    global _RUN
    if not os.getenv("WANDB_API_KEY"):
        LOGGER.info("WANDB_API_KEY is not set; W&B logging is disabled.")
        _RUN = None
        return None
    try:
        import wandb

        _RUN = wandb.init(project=project, name=run_name, config=config or {})
    except Exception as exc:  # noqa: BLE001 - tracking must never break the core pipeline.
        LOGGER.warning("Failed to initialize W&B; continuing without tracking: %s", exc)
        _RUN = None
    return _RUN


def log_metrics(metrics_dict: dict[str, float | int | str]) -> None:
    """Log metrics to W&B if a run is active."""
    if _RUN is None:
        return
    try:
        _RUN.log(metrics_dict)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Failed to log W&B metrics: %s", exc)


def log_artifact(path: str | Path, name: str, type: str) -> None:
    """Log a file artifact to W&B if a run is active."""
    if _RUN is None:
        return
    try:
        import wandb

        artifact = wandb.Artifact(name=name, type=type)
        artifact.add_file(str(path))
        _RUN.log_artifact(artifact)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Failed to log W&B artifact %s: %s", name, exc)


def finish() -> None:
    """Finish the active W&B run if one exists."""
    global _RUN
    if _RUN is None:
        return
    try:
        _RUN.finish()
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Failed to finish W&B run: %s", exc)
    finally:
        _RUN = None
