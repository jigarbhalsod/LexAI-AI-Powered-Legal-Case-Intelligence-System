"""Evaluate retrieval quality across sparse, dense, hybrid, and reranked search."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embeddings.bm25_index import search as bm25_search
from retrieval.faiss_store import search as dense_search
from retrieval.hybrid_retriever import hybrid_search
from retrieval.reranker import rerank
from tracking import wandb_logger

Judgement = tuple[str, set[str]]

EVAL_PAIRS: list[Judgement] = [
    ("Section 420 IPC forged approval letter", {"state_vs_arjun_mehta_chunk_4", "state_vs_arjun_mehta_chunk_5"}),
    ("forged bank documents housing society", {"state_vs_arjun_mehta_chunk_1", "state_vs_arjun_mehta_chunk_2", "state_vs_arjun_mehta_chunk_5"}),
    ("conviction under Section 468 IPC", {"state_vs_arjun_mehta_chunk_4", "state_vs_arjun_mehta_chunk_6"}),
    ("trial court acquittal set aside", {"state_vs_arjun_mehta_chunk_3", "state_vs_arjun_mehta_chunk_6"}),
    ("forensic report printer forged letterhead", {"state_vs_arjun_mehta_chunk_4"}),
    ("498A matrimonial settlement quashing", {"riya_sharma_vs_state_delhi_chunk_1", "riya_sharma_vs_state_delhi_chunk_4", "riya_sharma_vs_state_delhi_chunk_6"}),
    ("streedhan articles permanent alimony", {"riya_sharma_vs_state_delhi_chunk_2"}),
    ("Section 406 IPC dowry jewellery", {"riya_sharma_vs_state_delhi_chunk_1", "riya_sharma_vs_state_delhi_chunk_4"}),
    ("Section 34 IPC common intention", {"riya_sharma_vs_state_delhi_chunk_5"}),
    ("FIR quashed against named accused", {"riya_sharma_vs_state_delhi_chunk_6"}),
    ("sedition public speech university lecturer", {"union_of_india_vs_kavita_nair_chunk_1"}),
    ("Section 124A IPC constitutional free speech", {"union_of_india_vs_kavita_nair_chunk_4"}),
    ("Section 153A promoting enmity groups", {"union_of_india_vs_kavita_nair_chunk_5"}),
    ("Section 152 BNS retrospective application", {"union_of_india_vs_kavita_nair_chunk_2", "union_of_india_vs_kavita_nair_chunk_5"}),
    ("appeal dismissed interim protection upheld", {"union_of_india_vs_kavita_nair_chunk_6"}),
]


def precision_at_k(results: list[dict[str, object]], relevant: set[str], k: int = 5) -> float:
    """Compute precision at k."""
    retrieved = [str(result["chunk_id"]) for result in results[:k]]
    return len(set(retrieved) & relevant) / k


def recall_at_k(results: list[dict[str, object]], relevant: set[str], k: int = 5) -> float:
    """Compute recall at k."""
    retrieved = [str(result["chunk_id"]) for result in results[:k]]
    return len(set(retrieved) & relevant) / len(relevant)


def reciprocal_rank(results: list[dict[str, object]], relevant: set[str]) -> float:
    """Compute reciprocal rank for the first relevant result."""
    for rank, result in enumerate(results, start=1):
        if str(result["chunk_id"]) in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_config(name: str, search_fn: Callable[[str], list[dict[str, object]]]) -> dict[str, float]:
    """Evaluate a retrieval configuration over all manual judgements."""
    precisions: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    for query, relevant in EVAL_PAIRS:
        results = search_fn(query)
        precisions.append(precision_at_k(results, relevant))
        recalls.append(recall_at_k(results, relevant))
        reciprocal_ranks.append(reciprocal_rank(results, relevant))
    metrics = {
        "precision_at_5": sum(precisions) / len(precisions),
        "recall_at_5": sum(recalls) / len(recalls),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
    }
    wandb_logger.init_run(config={"configuration": name, "query_count": len(EVAL_PAIRS)}, run_name=f"retrieval_eval_{name}")
    wandb_logger.log_metrics(metrics)
    wandb_logger.finish()
    return metrics


def evaluate_all() -> dict[str, dict[str, float]]:
    """Evaluate all retrieval configurations."""
    return {
        "bm25": evaluate_config("bm25", lambda query: bm25_search(query, top_k=5)),
        "dense": evaluate_config("dense", lambda query: dense_search(query, top_k=5)),
        "hybrid": evaluate_config("hybrid", lambda query: hybrid_search(query, top_k=5, alpha=0.5)),
        "hybrid_reranked": evaluate_config(
            "hybrid_reranked",
            lambda query: rerank(query, hybrid_search(query, top_k=20, alpha=0.5), top_k=5),
        ),
    }


def main() -> None:
    """Run retrieval evaluation and print a comparison table."""
    results = evaluate_all()
    print("configuration\tP@5\tR@5\tMRR")
    for name, metrics in results.items():
        print(f"{name}\t{metrics['precision_at_5']:.3f}\t{metrics['recall_at_5']:.3f}\t{metrics['mrr']:.3f}")


if __name__ == "__main__":
    main()
