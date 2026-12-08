"""Central configuration loaded from environment variables.
"""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Must run BEFORE Settings is defined: dataclass defaults are evaluated
# at import time, so .env values must already be in os.environ.
load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Immutable application settings (read-only at runtime)."""

    # Groq LLM
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    groq_temperature: float = float(os.getenv("GROQ_TEMPERATURE", "0"))
    groq_max_retries: int = int(os.getenv("GROQ_MAX_RETRIES", "2"))
    llm_timeout: int = int(os.getenv("LLM_TIMEOUT", "30"))

    # Embeddings and vector store
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    chroma_dir: str = os.getenv("CHROMA_DIR", "./chroma_db")
    collection_name: str = os.getenv("COLLECTION_NAME", "documents")

    # RAG tuning
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    relevance_threshold: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.3"))

    # API
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "10"))


# Single shared instance: every module imports this same object.
settings = Settings()
