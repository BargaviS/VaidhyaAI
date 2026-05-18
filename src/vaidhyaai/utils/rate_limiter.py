"""
VaidhyaAI — Rate Limiter
==========================
Protects the Gemini API key from abuse.
Tracks requests per IP per day using a local JSON store.
No database needed — simple, fast, effective for 100-500 users.

Design: JSON file chosen over Redis because:
- Zero cost, zero setup
- Human-readable for debugging
- Sufficient for our scale
"""

import json
from pathlib import Path
from datetime import datetime
from threading import Lock
from src.vaidhyaai.config.settings import config
from src.vaidhyaai.utils.logger import get_logger

logger = get_logger(__name__)

# Thread lock — prevents race condition if 2 requests arrive simultaneously
_lock = Lock()


def is_allowed(user_ip: str) -> tuple[bool, str]:
    """
    Check if user can make a request.
    Returns (allowed: bool, message: str)

    Usage:
        allowed, msg = is_allowed("192.168.1.1")
        if not allowed:
            st.error(msg)
    """
    today = datetime.utcnow().strftime("%Y-%m-%d")
    store = _load_store()

    with _lock:
        user_data = store.get(user_ip, {})
        last_date = user_data.get("date", "")
        count = user_data.get("count", 0)

        if last_date != today:
            count = 0                 # New day — reset count

        max_req = config.rate_limit.max_requests_per_user_per_day

        if count >= max_req:
            logger.warning(f"Rate limit hit: {user_ip} ({count} requests today)")
            return False, (
                f"You have used all {max_req} free requests for today. "
                f"Please come back tomorrow.\n"
                f"இன்று உங்கள் {max_req} கோரிக்கைகள் முடிந்துவிட்டன."
            )

        store[user_ip] = {"date": today, "count": count + 1}
        _save_store(store)

        remaining = max_req - (count + 1)
        logger.info(f"Request allowed: {user_ip} ({count+1}/{max_req} today)")
        return True, f"{remaining} requests remaining today."


def get_usage_stats() -> dict:
    """Returns today's usage — for monitoring."""
    today = datetime.utcnow().strftime("%Y-%m-%d")
    store = _load_store()
    today_users = {
        ip: data for ip, data in store.items()
        if data.get("date") == today
    }
    return {
        "total_users_today": len(today_users),
        "total_requests_today": sum(d["count"] for d in today_users.values()),
        "date": today,
    }


def _load_store() -> dict:
    path: Path = config.rate_limit.store_path
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, IOError):
        logger.error("Rate limit store corrupted — resetting")
        return {}


def _save_store(store: dict) -> None:
    path: Path = config.rate_limit.store_path
    path.write_text(
        json.dumps(store, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
