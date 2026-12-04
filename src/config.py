"""
Runtime configuration loader for SentinelVoice.

Reads environment variables (and an optional .env file) on demand so tests and
deployments can override settings like the history database path or Gemini key.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of runtime settings."""

    host: str
    port: int
    gemini_api_key: str
    gemini_model: str
    uncertainty_low: float
    uncertainty_high: float
    quiet_hour_start: int
    quiet_hour_end: int
    max_ledger_records: int
    history_db_path: str

    def active_llm_backend(self) -> str:
        """Return whether live Gemini or offline fallback is active for Tier 3."""
        return "live_gemini" if self.gemini_api_key else "offline_fallback"


def get_settings() -> Settings:
    """Read current environment variables and return a fresh Settings object."""
    load_dotenv(ROOT_DIR / ".env", override=False)
    return Settings(
        host=os.getenv("SENTINEL_HOST", "127.0.0.1"),
        port=int(os.getenv("SENTINEL_PORT", "8000")),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        uncertainty_low=float(os.getenv("SENTINEL_UNCERTAINTY_LOW", "0.52")),
        uncertainty_high=float(os.getenv("SENTINEL_UNCERTAINTY_HIGH", "0.62")),
        quiet_hour_start=int(os.getenv("SENTINEL_CALL_START_HOUR", "8")),
        quiet_hour_end=int(os.getenv("SENTINEL_CALL_END_HOUR", "19")),
        max_ledger_records=int(os.getenv("SENTINEL_MAX_LEDGER", "20000")),
        history_db_path=os.getenv(
            "SENTINEL_HISTORY_DB", str(ROOT_DIR / "data" / "audit_history.db")
        ),
    )
