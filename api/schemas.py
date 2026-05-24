"""Pydantic schemas for the LexAI API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Request body for hybrid legal search."""

    query: str
    top_k: int = Field(default=5, ge=1, le=50)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)


class CaseChunk(BaseModel):
    """A retrieved legal case chunk."""

    chunk_id: str
    doc_id: str
    text: str
    score: float
    entities: dict[str, list[str]] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Response body for legal search."""

    query: str
    results: list[CaseChunk]
    latency_ms: float


class QARequest(BaseModel):
    """Request body for legal QA."""

    question: str
    top_k: int = Field(default=5, ge=1, le=20)


class QAResponse(BaseModel):
    """Response body for legal QA."""

    question: str
    answer: str
    sources: list[str]
    plain_language_summary: str
    latency_ms: float


class EntityRequest(BaseModel):
    """Request body for document-level entity extraction."""

    doc_id: str


class EntityResponse(BaseModel):
    """Response body for document-level entity extraction."""

    doc_id: str
    entities: dict[str, list[str]]


class PlainLanguageRequest(BaseModel):
    """Request body for plain-language charge explanation."""

    ipc_sections: list[str]
    context: str


class PlainLanguageResponse(BaseModel):
    """Response body for plain-language charge explanation."""

    explanation: str


class HealthResponse(BaseModel):
    """Response body for service health."""

    status: str
    components: dict[str, Any]
