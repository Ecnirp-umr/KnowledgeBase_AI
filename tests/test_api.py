"""API and logic tests. Run with: pytest -q

These tests do not call Groq, so they need no API key or internet.
"""
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.main import app
from app.rag_chain import filter_relevant

client = TestClient(app)


def test_health() -> None:
    """Health endpoint should respond with a known status."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in {"ok", "degraded"}


def test_upload_rejects_bad_extension() -> None:
    """Unsupported file types should be rejected with 400."""
    response = client.post("/upload", files={"file": ("a.exe", b"data")})
    assert response.status_code == 400


def test_ask_validates_short_question() -> None:
    """Questions shorter than 3 characters fail validation (422)."""
    response = client.post("/ask", json={"question": "hi"})
    assert response.status_code == 422


def test_ask_validates_top_k_range() -> None:
    """top_k above 20 fails validation (422)."""
    response = client.post("/ask", json={"question": "valid question", "top_k": 50})
    assert response.status_code == 422


def test_filter_relevant_drops_low_scores() -> None:
    """Chunks below the threshold are removed."""
    results = [
        (Document(page_content="good"), 0.8),
        (Document(page_content="bad"), 0.1),
    ]
    kept = filter_relevant(results, threshold=0.3)
    assert [d.page_content for d, _ in kept] == ["good"]
