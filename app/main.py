"""FastAPI app exposing /health, /upload and /ask.

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8123/docs
"""
import logging
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.config import settings
from app.ingestion import SUPPORTED_EXTENSIONS, load_document, split_documents
from app.rag_chain import answer_question
from app.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    Source,
    UploadResponse,
)
from app.vector_store import add_chunks, count_chunks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="KnowledgeBase AI",
    description="An intelligent document assistant that answers questions using retrieved document context and LLMs.",
    version="2.0.0",
)

PREVIEW_CHARS = 200


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness check; reports 'degraded' if the vector store is unreachable."""
    try:
        return HealthResponse(status="ok", chunks_indexed=count_chunks())
    except Exception:  # noqa: BLE001 - health must never crash
        logger.exception("Vector store health check failed")
        return HealthResponse(status="degraded", chunks_indexed=0)


@app.post("/upload", response_model=UploadResponse)
def upload(file: UploadFile = File(...)) -> UploadResponse:
    """Upload a PDF/TXT/MD file, chunk it, embed it and store it.

    Defined with plain `def` (not async) so FastAPI runs this blocking,
    CPU-heavy work in a thread pool instead of blocking the event loop.
    """
    filename = Path(file.filename or "").name  # strip any path parts
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, f"Allowed types: {sorted(SUPPORTED_EXTENSIONS)}")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / filename
        with tmp_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        if tmp_path.stat().st_size > max_bytes:
            raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")

        try:
            chunks = split_documents(load_document(tmp_path))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

        added = add_chunks(chunks)

    logger.info("Ingested %s (%d chunks)", filename, added)
    return UploadResponse(filename=filename, chunks_added=added)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer a question using retrieved document chunks and Groq."""
    if count_chunks() == 0:
        raise HTTPException(400, "No documents indexed. Call /upload first.")

    top_k = request.top_k or settings.top_k
    try:
        result = answer_question(request.question, top_k)
    except ValueError as exc:  # e.g. missing GROQ_API_KEY
        raise HTTPException(500, str(exc)) from exc
    except Exception as exc:  # e.g. Groq down, rate limit, network error
        logger.exception("Failed to answer question")
        raise HTTPException(503, "LLM or vector store unavailable.") from exc

    sources = [
        Source(
            source=doc.metadata.get("source", "unknown"),
            page=doc.metadata.get("page"),
            score=round(score, 3),
            preview=doc.page_content[:PREVIEW_CHARS],
        )
        for doc, score in result.results
    ]
    return AskResponse(answer=result.answer, route=result.route, sources=sources)
