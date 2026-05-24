"""Tests for LexAI FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app


def test_health_response_contains_expected_keys() -> None:
    """Health endpoint should expose status and component keys."""
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert "status" in body
    assert "components" in body


def test_all_post_endpoints_return_200_for_valid_input() -> None:
    """All main API endpoints should accept valid requests."""
    with TestClient(app) as client:
        responses = [
            client.post("/search", json={"query": "Section 420 IPC", "top_k": 2, "alpha": 0.5}),
            client.post("/qa", json={"question": "what does sedition require", "top_k": 2}),
            client.post("/entities", json={"doc_id": "state_vs_arjun_mehta"}),
            client.post("/explain", json={"ipc_sections": ["Section 420 IPC"], "context": "forged letter"}),
        ]
    assert all(response.status_code == 200 for response in responses)


def test_invalid_input_returns_422() -> None:
    """Invalid request payloads should be rejected by Pydantic validation."""
    with TestClient(app) as client:
        response = client.post("/search", json={"query": "x", "top_k": 0})
    assert response.status_code == 422
