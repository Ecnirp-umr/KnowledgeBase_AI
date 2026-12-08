"""Pydantic models that define the API contract.
"""
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Body for the /ask endpoint."""

    question: str = Field(..., min_length=3, max_length=1000)

    top_k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    """A retrieved chunk used as evidence for the answer."""

    source: str
    page: int | None = None  
    score: float
    preview: str


class AskResponse(BaseModel):
    """Answer returned by the /ask endpoint."""

    answer: str
    route: str  
    sources: list[Source]


class UploadResponse(BaseModel):
    """Result of ingesting a document."""

    filename: str
    chunks_added: int


class HealthResponse(BaseModel):
    """Service health status."""

    status: str  
    chunks_indexed: int
