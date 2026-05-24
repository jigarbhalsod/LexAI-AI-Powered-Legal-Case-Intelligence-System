"""FastAPI application entrypoint for LexAI."""

from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.schemas import (
    EntityRequest,
    EntityResponse,
    HealthResponse,
    PlainLanguageRequest,
    PlainLanguageResponse,
    QARequest,
    QAResponse,
    SearchRequest,
    SearchResponse,
)
from ner.ner_pipeline import extract_entities, extract_from_chunks
from rag.agent import run_agent
from rag.plain_language import summarize_outcome, translate_charges
from retrieval.hybrid_retriever import hybrid_search
from retrieval.reranker import rerank

CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks" / "chunks.json"
STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI) -> Any:
    """Load reusable component handles at application startup."""
    STATE["components"] = {
        "hybrid_retriever": True,
        "reranker": True,
        "rag_agent": True,
        "ner_pipeline": True,
        "plain_language": True,
    }
    LOGGER.info("LexAI API components initialized: %s", STATE["components"])
    yield
    STATE.clear()


app = FastAPI(title="LexAI", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _latency_ms(start: float) -> float:
    """Return elapsed latency in milliseconds."""
    return round((time.perf_counter() - start) * 1000, 2)


def _chunks_for_doc(doc_id: str) -> list[dict[str, Any]]:
    """Load all chunks for one document ID."""
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    return [chunk for chunk in chunks if chunk["doc_id"] == doc_id]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return API health and component status."""
    return HealthResponse(status="ok", components=STATE.get("components", {}))


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    """Run hybrid search, rerank results, and enrich chunks with NER entities."""
    start = time.perf_counter()
    try:
        candidates = hybrid_search(request.query, top_k=max(request.top_k * 4, 10), alpha=request.alpha)
        results = rerank(request.query, candidates, top_k=request.top_k)
        enriched = []
        for result in results:
            score = float(result.get("cross_encoder_score", result["score"]))
            enriched.append({**result, "score": score, "entities": extract_entities(result["text"])})
        return SearchResponse(query=request.query, results=enriched, latency_ms=_latency_ms(start))
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Search failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/qa", response_model=QAResponse)
def qa(request: QARequest) -> QAResponse:
    """Answer a legal question through the agentic RAG workflow."""
    start = time.perf_counter()
    try:
        result = run_agent(request.question)
        answer = result.get("answer") or result.get("explanation") or json.dumps(result, ensure_ascii=False)
        sources = [f"{source['doc_id']}:{source['chunk_id']}" for source in result.get("sources", [])]
        return QAResponse(
            question=request.question,
            answer=answer,
            sources=sources,
            plain_language_summary=summarize_outcome("", answer),
            latency_ms=_latency_ms(start),
        )
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("QA failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/entities", response_model=EntityResponse)
def entities(request: EntityRequest) -> EntityResponse:
    """Extract entities from all chunks belonging to a document ID."""
    chunks = _chunks_for_doc(request.doc_id)
    if not chunks:
        raise HTTPException(status_code=404, detail=f"No chunks found for doc_id={request.doc_id}")
    return EntityResponse(doc_id=request.doc_id, entities=extract_from_chunks(chunks))


@app.post("/explain", response_model=PlainLanguageResponse)
def explain(request: PlainLanguageRequest) -> PlainLanguageResponse:
    """Explain legal charges in plain language."""
    try:
        return PlainLanguageResponse(explanation=translate_charges(request.ipc_sections, request.context))
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Plain-language explanation failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
