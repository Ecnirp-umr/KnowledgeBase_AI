"""Embedding model and vector database access.

"""
import hashlib
import logging
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return the embedding model, loaded once and reused.

    normalize_embeddings=True makes cosine similarity behave correctly.
    """
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """Return a persistent Chroma vector store, created once and reused."""
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )


def _chunk_id(chunk: Document) -> str:
    """Build a deterministic ID so re-uploading a file does not duplicate chunks."""
    key = (
        f"{chunk.metadata.get('source')}|{chunk.metadata.get('page')}|"
        f"{chunk.page_content}"
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def add_chunks(chunks: list[Document]) -> int:
    """Embed and store chunks in the vector store.

    Args:
        chunks: Chunked documents.

    Returns:
        Number of unique chunks stored.
    """
    if not chunks:
        return 0
    # dict removes duplicate IDs inside one batch (identical chunks).
    unique = {_chunk_id(c): c for c in chunks}
    get_vector_store().add_documents(
        documents=list(unique.values()), ids=list(unique.keys())
    )
    logger.info("Stored %d chunks", len(unique))
    return len(unique)


def search(query: str, k: int) -> list[tuple[Document, float]]:
    """Return the top-k chunks with relevance scores (higher is more similar).

    Args:
        query: User question.
        k: Number of chunks to return.

    Returns:
        List of (chunk, score) pairs, best first.
    """
    return get_vector_store().similarity_search_with_relevance_scores(query, k=k)


def count_chunks() -> int:
    """Return the total number of chunks indexed."""
    return get_vector_store()._collection.count()  
