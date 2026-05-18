"""
VaidhyaAI — Central Configuration
===================================
Single source of truth for ALL config.
No magic strings anywhere else in the codebase.
Every environment variable has a safe default.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import os
from dotenv import load_dotenv

# ── Load .env file ───────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[3]
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class APIConfig:
    """LLM API settings."""
    gemini_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    model_name: str = "gemini-2.0-flash"
    max_tokens: int = 1024
    temperature: float = 0.2          # Low = consistent medical answers
    request_timeout: int = 30         # seconds


@dataclass(frozen=True)
class RateLimitConfig:
    """Protects API key from abuse."""
    max_requests_per_user_per_day: int = 5
    max_file_size_mb: int = 5
    max_text_chars: int = 3000        # Sent to LLM — controls cost
    store_path: Path = field(
        default_factory=lambda: BASE_DIR / "data" / "rate_limit_store.json"
    )


@dataclass(frozen=True)
class CacheConfig:
    """Response caching — same question = zero API call."""
    enabled: bool = True
    ttl_seconds: int = 3600           # 1 hour
    max_size: int = 128               # Max cached responses in memory


@dataclass(frozen=True)
class RAGConfig:
    """Retrieval Augmented Generation pipeline."""
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k_results: int = 3
    knowledge_dir: Path = field(
        default_factory=lambda: BASE_DIR / "data" / "medical_knowledge"
    )
    chroma_dir: Path = field(
        default_factory=lambda: BASE_DIR / "data" / "chroma_db"
    )
    collection_name: str = "medical_knowledge"


@dataclass(frozen=True)
class AppConfig:
    """Streamlit app settings."""
    title: str = "VaidhyaAI"
    subtitle: str = "உங்கள் மருத்துவ அறிக்கையை புரிந்துகொள்ளுங்கள்"
    version: str = "1.0.0"
    supported_languages: tuple = ("Tamil", "English")
    supported_file_types: tuple = ("pdf", "png", "jpg", "jpeg")
    env: str = field(
        default_factory=lambda: os.getenv("APP_ENV", "development")
    )


@dataclass(frozen=True)
class LogConfig:
    """Structured logging config."""
    level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )
    log_dir: Path = field(
        default_factory=lambda: BASE_DIR / "logs"
    )
    log_file: str = "vaidhyaai.log"
    max_bytes: int = 5 * 1024 * 1024  # 5MB per log file
    backup_count: int = 3             # Keep 3 rotated logs


@dataclass(frozen=True)
class SafetyConfig:
    """Medical safety guardrails."""
    disclaimer_tamil: str = (
        "⚠️ இது மருத்துவ ஆலோசனை அல்ல. "
        "உங்கள் மருத்துவரை அவசியம் அணுகவும்."
    )
    disclaimer_english: str = (
        "⚠️ This is not medical advice. "
        "Always consult a qualified doctor."
    )
    blocked_keywords: tuple = (
        "diagnose", "diagnosis", "cure", "treat",
        "medicine", "dosage", "prescription",
    )


@dataclass(frozen=True)
class Config:
    """
    Single global config object.
    Import anywhere: from src.vaidhyaai.config.settings import config
    """
    api: APIConfig = field(default_factory=APIConfig)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    app: AppConfig = field(default_factory=AppConfig)
    log: LogConfig = field(default_factory=LogConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    def validate(self) -> None:
        """Called at startup. Fails fast if config is broken."""
        if not self.api.gemini_key:
            raise EnvironmentError(
                "GEMINI_API_KEY not set. "
                "Copy .env.example to .env and add your key."
            )
        if not self.rag.knowledge_dir.exists():
            raise FileNotFoundError(
                f"Medical knowledge dir missing: {self.rag.knowledge_dir}"
            )


config = Config()
