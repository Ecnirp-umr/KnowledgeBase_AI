"""Retrieval filtering and answer generation with Groq.

"""
import logging
from dataclasses import dataclass
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq

from app.config import settings
from app.vector_store import search

logger = logging.getLogger(__name__)

FALLBACK_ANSWER = "I don't know based on the provided documents."

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer ONLY using the context below. "
            f'If the answer is not in the context, say "{FALLBACK_ANSWER}" '
            "Cite sources like [source, page].\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


@dataclass
class RAGResult:
    """Output of the RAG pipeline for one question."""

    answer: str
    route: str
    results: list[tuple[Document, float]]


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    """Create the Groq chat model once.

    Raises:
        ValueError: If GROQ_API_KEY is missing.
    """
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")
    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=settings.groq_temperature,  
        max_retries=settings.groq_max_retries,  
        timeout=settings.llm_timeout,
    )


@lru_cache(maxsize=1)
def get_chain() -> Runnable:
    """Build the chain once: prompt -> Groq LLM -> plain string."""
    return PROMPT | get_llm() | StrOutputParser()


def format_context(docs: list[Document]) -> str:
    """Join chunks into one context string with source labels."""
    return "\n\n---\n\n".join(
        f"[{d.metadata.get('source')}, page {d.metadata.get('page', '-')}]\n"
        f"{d.page_content}"
        for d in docs
    )


def filter_relevant(
    results: list[tuple[Document, float]], threshold: float
) -> list[tuple[Document, float]]:
    """Keep only chunks whose score is at least the threshold."""
    return [(doc, score) for doc, score in results if score >= threshold]


def answer_question(question: str, top_k: int) -> RAGResult:
    """Run the full RAG flow for one question.

    Args:
        question: User question.
        top_k: Number of chunks to retrieve before filtering.

    Returns:
        RAGResult with the answer, the route taken and the chunks used.
    """
    results = filter_relevant(search(question, k=top_k), settings.relevance_threshold)

    if not results:
        logger.info("No relevant chunks found; returning fallback")
        return RAGResult(answer=FALLBACK_ANSWER, route="fallback", results=[])

    docs = [doc for doc, _ in results]
    answer = get_chain().invoke(
        {"question": question, "context": format_context(docs)}
    )
    return RAGResult(answer=answer, route="rag", results=results)
