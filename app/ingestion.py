"""Document loading and chunking.
"""
import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import settings

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def load_document(file_path: Path) -> list[Document]:
    """Load a PDF or text file into LangChain Documents.

    Args:
        file_path: Path to the file on disk.

    Returns:
        One Document per PDF page, or one Document for a text file.

    Raises:
        ValueError: If the file type is unsupported or has no text.
    """
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}")

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        docs = [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": file_path.name, "page": page_number},
            )
            for page_number, page in enumerate(reader.pages, start=1)
        ]
    else:
        # utf-8 for consistent behaviour across OSes; "replace" marks bad
        # bytes with a placeholder instead of silently dropping them.
        text = file_path.read_text(encoding="utf-8", errors="replace")
        docs = [Document(page_content=text, metadata={"source": file_path.name})]

    # Drop empty / whitespace-only pages (e.g. image-only pages).
    docs = [d for d in docs if d.page_content.strip()]
    if not docs:
        raise ValueError("No extractable text found (scanned PDF?).")
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    """Split documents into overlapping chunks.

    RecursiveCharacterTextSplitter tries paragraph, line, sentence and
    then word boundaries, so chunks keep their meaning. Overlap keeps
    facts that fall across a chunk boundary.

    Args:
        docs: Documents to split.

    Returns:
        Chunk Documents with the original metadata kept.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info("Split %d docs into %d chunks", len(docs), len(chunks))
    return chunks
