"""Paths and constants used by the standalone UDA Hub project."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)
DATA_ROOT = PROJECT_ROOT / "data"


def _project_path(environment_name: str, default: Path) -> Path:
    configured = Path(os.getenv(environment_name, str(default)))
    return configured if configured.is_absolute() else PROJECT_ROOT / configured


CORE_DB_PATH = _project_path("UDA_HUB_CORE_DB_PATH", DATA_ROOT / "core" / "udahub.db")
CULTPASS_DB_PATH = _project_path("UDA_HUB_CULTPASS_DB_PATH", DATA_ROOT / "external" / "cultpass.db")
ARTICLES_PATH = DATA_ROOT / "external" / "cultpass_articles.jsonl"
USERS_PATH = DATA_ROOT / "external" / "cultpass_users.jsonl"
EXPERIENCES_PATH = DATA_ROOT / "external" / "cultpass_experiences.jsonl"
LOG_PATH = _project_path("UDA_HUB_LOG_PATH", PROJECT_ROOT / "logs" / "runtime_events.jsonl")

ACCOUNT_ID = "cultpass"
ACCOUNT_NAME = "CultPass Card"
KNOWLEDGE_CONFIDENCE_THRESHOLD = float(os.getenv("UDA_HUB_KNOWLEDGE_CONFIDENCE_THRESHOLD", "0.62"))
DEFAULT_MODEL = os.getenv("UDA_HUB_MODEL", "gpt-5.6-luna")
DEFAULT_EMBEDDING_MODEL = os.getenv("UDA_HUB_EMBEDDING_MODEL", "text-embedding-3-small")
DEFAULT_REASONING_EFFORT = os.getenv("UDA_HUB_REASONING_EFFORT", "none")
LIVE_TIMEOUT_SECONDS = float(os.getenv("UDA_HUB_LIVE_TIMEOUT_SECONDS", "90"))
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", os.getenv("OPENAI_API_BASE", "")).strip().rstrip("/")


def validate_live_configuration() -> dict[str, str | float]:
    """Validate safe-to-display live settings before an API request is made."""
    if DEFAULT_MODEL != "gpt-5.6-luna":
        raise ValueError("UDA_HUB_MODEL must be gpt-5.6-luna for live UDA Hub decisions.")
    if not DEFAULT_EMBEDDING_MODEL.strip():
        raise ValueError("UDA_HUB_EMBEDDING_MODEL cannot be blank.")
    if DEFAULT_REASONING_EFFORT not in {"none", "minimal", "low", "medium", "high", "xhigh"}:
        raise ValueError("UDA_HUB_REASONING_EFFORT must be a supported GPT reasoning setting.")
    if not 0.0 <= KNOWLEDGE_CONFIDENCE_THRESHOLD <= 1.0:
        raise ValueError("UDA_HUB_KNOWLEDGE_CONFIDENCE_THRESHOLD must be between 0 and 1.")
    if LIVE_TIMEOUT_SECONDS <= 0:
        raise ValueError("UDA_HUB_LIVE_TIMEOUT_SECONDS must be greater than zero.")
    api_key = os.getenv("OPENAI_API_KEY", "")
    if api_key.startswith("voc-") and not OPENAI_BASE_URL:
        raise ValueError("A Vocareum key requires OPENAI_BASE_URL from the Vocareum AI panel.")
    if OPENAI_BASE_URL and not OPENAI_BASE_URL.startswith(("https://", "http://")):
        raise ValueError("OPENAI_BASE_URL must be an http or https URL.")
    return {
        "model": DEFAULT_MODEL,
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "reasoning_effort": DEFAULT_REASONING_EFFORT,
        "confidence_threshold": KNOWLEDGE_CONFIDENCE_THRESHOLD,
        "timeout_seconds": LIVE_TIMEOUT_SECONDS,
        "provider": "vocareum" if api_key.startswith("voc-") else "openai",
        "base_url_configured": str(bool(OPENAI_BASE_URL)).lower(),
    }
