"""Agentic RAG workflow across retrieval, QA, NER, and plain-language tools."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ner.ner_pipeline import extract_from_chunks
from rag.plain_language import translate_charges
from rag.rag_chain import answer_question
from retrieval.hybrid_retriever import hybrid_search
from retrieval.reranker import rerank

CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks" / "chunks.json"


@tool
def search_cases(query: str) -> str:
    """Find case chunks similar to the user query.

    Args:
        query: Legal query used for hybrid retrieval and reranking.

    Returns:
        JSON string containing reranked case chunk candidates.
    """
    candidates = hybrid_search(query, top_k=10)
    results = rerank(query, candidates, top_k=5)
    return json.dumps(results, ensure_ascii=False)


@tool
def answer_legal_question(question: str) -> str:
    """Answer a legal question using the LexAI RAG chain.

    Args:
        question: Legal question to answer with retrieved judgement context.

    Returns:
        JSON string containing answer text and source identifiers.
    """
    return json.dumps(answer_question(question, top_k=5), ensure_ascii=False)


@tool
def extract_entities_from_case(doc_id: str) -> str:
    """Extract legal entities from all chunks for a document ID.

    Args:
        doc_id: Document identifier whose chunks should be processed.

    Returns:
        JSON string containing extracted entities grouped by label.
    """
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    selected = [chunk for chunk in chunks if chunk["doc_id"] == doc_id]
    return json.dumps(extract_from_chunks(selected), ensure_ascii=False)


@tool
def explain_in_plain_language(payload: str) -> str:
    """Explain charges in simple language from a JSON payload.

    Args:
        payload: JSON string containing ``ipc_sections`` and ``context`` fields.

    Returns:
        Plain-language explanation of the supplied charges.
    """
    data = json.loads(payload)
    return translate_charges(data.get("ipc_sections", []), data.get("context", ""))


TOOLS = [search_cases, answer_legal_question, extract_entities_from_case, explain_in_plain_language]


def _top_doc_id(results: list[dict[str, Any]]) -> str | None:
    """Return the document ID of the top result.

    Args:
        results: Ranked retrieval result dictionaries.

    Returns:
        The top result document ID, or ``None`` when no result is available.
    """
    return results[0]["doc_id"] if results else None


def run_agent(query: str) -> dict[str, Any]:
    """Run a multi-step legal agent workflow based on query intent.

    Args:
        query: User question or instruction for legal case intelligence.

    Returns:
        Agent result dictionary containing the selected tool output.
    """
    lowered = query.lower()
    if "similar" in lowered or "find cases" in lowered:
        results = json.loads(search_cases.invoke(query))
        return {"tool": "search_cases", "results": results}
    if "parties" in lowered or "sections" in lowered or "entities" in lowered:
        doc_id = query.split()[-1]
        if "_vs_" not in doc_id:
            search_results = json.loads(search_cases.invoke(query))
            doc_id = _top_doc_id(search_results) or doc_id
        return {"tool": "extract_entities_from_case", "doc_id": doc_id, "entities": json.loads(extract_entities_from_case.invoke(doc_id))}
    if "plain" in lowered or "simple" in lowered or "explain this charge" in lowered:
        search_results = json.loads(search_cases.invoke(query))
        doc_id = _top_doc_id(search_results)
        chunks = [result for result in search_results if result["doc_id"] == doc_id]
        entities = extract_from_chunks(chunks)
        sections = entities.get("IPC_SECTION", []) + entities.get("BNS_SECTION", [])
        context = " ".join(chunk["text"] for chunk in chunks)
        explanation = explain_in_plain_language.invoke(json.dumps({"ipc_sections": sections, "context": context}, ensure_ascii=False))
        return {"tool": "multi_step_plain_language", "doc_id": doc_id, "entities": entities, "explanation": explanation}
    return {"tool": "answer_legal_question", **json.loads(answer_legal_question.invoke(query))}


def main() -> None:
    """Run four sample agent queries covering the available tools.

    Args:
        None.

    Returns:
        None.
    """
    queries = [
        "find cases similar to forged bank approval letters",
        "what does the law say about criticism of government policy as sedition",
        "what are the parties and sections in case state_vs_arjun_mehta",
        "explain this charge in simple terms for matrimonial cruelty",
    ]
    for query in queries:
        print(f"\nQuery: {query}")
        print(json.dumps(run_agent(query), ensure_ascii=False, indent=2)[:1200])


if __name__ == "__main__":
    main()
