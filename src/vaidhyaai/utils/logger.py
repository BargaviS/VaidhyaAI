"""
VaidhyaAI — Structured Logger
================================
One logger for the entire system.
Writes to both console and rotating file.
Never logs user data or report content — privacy first.
"""

import logging
import logging.handlers
from pathlib import Path
from src.vaidhyaai.config.settings import config


def get_logger(name: str) -> logging.Logger:
    """
    Returns a named logger with file + console handlers.
    Usage: logger = get_logger(__name__)
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger                 # Already configured — don't add twice

    logger.setLevel(config.log.level)

    # ── Console handler ──────────────────────────────────
    console = logging.StreamHandler()
    console.setLevel(config.log.level)
    console.setFormatter(_formatter())
    logger.addHandler(console)

    # ── Rotating file handler ────────────────────────────
    log_dir: Path = config.log.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    file_handler = logging.handlers.RotatingFileHandler(
        filename=log_dir / config.log.log_file,
        maxBytes=config.log.max_bytes,
        backupCount=config.log.backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(config.log.level)
    file_handler.setFormatter(_formatter())
    logger.addHandler(file_handler)

    return logger


def _formatter() -> logging.Formatter:
    return logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
