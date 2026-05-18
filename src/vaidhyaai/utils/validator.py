"""
VaidhyaAI — Input Validator
==============================
Validates every file before it touches the pipeline.
Fail fast — catch bad input at the door, not deep inside.
"""

from dataclasses import dataclass
from src.vaidhyaai.config.settings import config
from src.vaidhyaai.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    is_valid: bool
    error: str = ""


def validate_file(file) -> ValidationResult:
    """
    Validates uploaded file.
    Returns ValidationResult with is_valid=True or error message.
    """
    if file is None:
        return ValidationResult(False, "No file uploaded.")

    name = file.name.lower()
    allowed = config.app.supported_file_types
    if not any(name.endswith(f".{ext}") for ext in allowed):
        return ValidationResult(
            False,
            f"Unsupported file type. Upload: {', '.join(allowed).upper()}"
        )

    content = file.read()
    file.seek(0)                      # Reset pointer after reading
    size_mb = len(content) / (1024 * 1024)
    max_mb = config.rate_limit.max_file_size_mb

    if size_mb > max_mb:
        return ValidationResult(
            False,
            f"File too large ({size_mb:.1f}MB). Max: {max_mb}MB."
        )

    logger.info(f"File validated: {name} ({size_mb:.2f}MB)")
    return ValidationResult(True)


def validate_question(question: str) -> ValidationResult:
    """Validates user question. Blocks empty or dangerous inputs."""
    if not question or not question.strip():
        return ValidationResult(False, "Please type your question.")

    if len(question.strip()) < 3:
        return ValidationResult(False, "Question too short.")

    if len(question) > 500:
        return ValidationResult(False, "Question too long. Keep under 500 chars.")

    logger.info("Question validated successfully")
    return ValidationResult(True)
