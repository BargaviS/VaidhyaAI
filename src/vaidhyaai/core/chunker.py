"""
VaidhyaAI — Text Chunker
==========================
Splits extracted report text into semantic chunks for RAG.

Design decisions (explain in interview):
1. Word-based chunking — preserves medical terms
2. Overlap between chunks — lab value and unit never split apart
3. Returns metadata with each chunk — retriever needs this for ranking
4. Filters empty chunks — garbage chunks waste vector DB space

Interview Q: "What is RAG and why do you need chunking?"
A: "RAG = Retrieval Augmented Generation. Instead of sending the entire
    report to the LLM (expensive, hits token limits), we split it into
    chunks, store in a vector database, retrieve only the 3 most relevant
    chunks per question. Reduces cost by 80%, improves accuracy."

Interview Q: "Why overlap between chunks?"
A: "A blood test might say 'Haemoglobin: 9.2' on one line and
    '(Normal: 12-17 g/dL)' on the next. Without overlap these split
    into different chunks and LLM loses context. Overlap keeps
    related values together."
"""

from dataclasses import dataclass, field
from src.vaidhyaai.config.settings import config
from src.vaidhyaai.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """
    A single text chunk with metadata.
    Metadata is stored in ChromaDB alongside the vector.
    """
    text: str
    index: int
    word_count: int = 0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.word_count = len(self.text.split())


def chunk_text(text: str, source: str = "medical_report") -> list[Chunk]:
    """
    Split text into overlapping chunks for RAG pipeline.

    Args:
        text: Clean extracted text from extractor.py
        source: Label for metadata

    Returns:
        List of Chunk objects ready for embedding

    Interview Q: "How do you choose chunk size?"
    A: "500 words ≈ 650 tokens. Gemini handles up to 2048 tokens
        per chunk. 500 balances context richness with retrieval
        precision. Too large = imprecise. Too small = loses context."
    """
    if not text or not text.strip():
        logger.warning("Empty text passed to chunker")
        return []

    words = text.split()
    if not words:
        return []

    chunk_size = config.rag.chunk_size
    overlap    = config.rag.chunk_overlap
    chunks     = []
    start      = 0
    index      = 0

    while start < len(words):
        end            = min(start + chunk_size, len(words))
        chunk_text_str = " ".join(words[start:end])

        if len(chunk_text_str.strip()) > 20:   # Skip near-empty chunks
            chunks.append(Chunk(
                text=chunk_text_str,
                index=index,
                metadata={
                    "source":      source,
                    "chunk_index": index,
                    "word_count":  end - start,
                    "start_word":  start,
                    "end_word":    end,
                }
            ))
            index += 1

        if end >= len(words):
            break

        start += chunk_size - overlap   # Sliding window

    logger.info(
        f"Chunked '{source}': {len(words)} words → "
        f"{len(chunks)} chunks (size={chunk_size}, overlap={overlap})"
    )
    return chunks


def get_chunk_stats(chunks: list[Chunk]) -> dict:
    """
    Returns statistics about chunks.
    Used in monitoring and paper accuracy measurements.
    """
    if not chunks:
        return {"total_chunks": 0, "avg_words": 0, "total_words": 0}

    total_words = sum(c.word_count for c in chunks)
    return {
        "total_chunks":        len(chunks),
        "avg_words_per_chunk": round(total_words / len(chunks), 1),
        "total_words":         total_words,
        "min_words":           min(c.word_count for c in chunks),
        "max_words":           max(c.word_count for c in chunks),
    }
