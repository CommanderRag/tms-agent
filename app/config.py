"""Application settings loaded from environment variables and the project .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root, so the .env file is found regardless of the process working directory.
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    """Runtime configuration for the Dellivery NDR rescue pilot backend.

    Every field can be overridden by an environment variable of the same name
    (case-insensitive) or by a key in the project-root ``.env`` file.
    """

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Service identity ---
    app_name: str = "dellivery-ndr-rescue"
    log_level: str = "INFO"

    # --- TMS sandbox integration ---
    tms_base_url: str = "https://d2fx6o52qv8n2b.cloudfront.net"
    # Default API key. Eval hooks may pass a dynamic key per call instead.
    tms_api_key: str | None = None
    tms_timeout_seconds: float = 15.0
    # Per-key rate limit. The sandbox allows 30 req/min; 26 leaves headroom.
    tms_rate_limit_per_minute: int = 26
    # Retries for 5xx / 429 / network errors: 0.5s, 1s, 2s, 4s (+ jitter).
    tms_max_retries: int = 4
    tms_backoff_base_seconds: float = 0.5
    # The TMS paginates NDR lists at 50 items per page.
    tms_page_size: int = 50

    # --- Database ---
    # SQLite (aiosqlite) for local dev; switch to postgresql+asyncpg://... in prod.
    database_url: str = "sqlite+aiosqlite:///./dellivery.db"

    # --- Feature flags ---
    # When true, /api/eval/* grader hooks are mounted.
    enable_eval_hooks: bool = False

    # --- LLM client ------------------------------------------------------
    # OpenAI-compatible chat-completions client (see app/llm_client.py).
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str | None = None
    llm_model: str = "openai/gpt-4o-mini"
    llm_timeout_seconds: float | None = None
    # Per-1M-token price in USD (0.0 = no cost model); INR conversion below.
    llm_cost_per_million_tokens_usd: float = 0.0
    # Static exchange rate: 1 USD = this many INR.
    usd_to_inr: float = 83.0


@lru_cache
def get_settings() -> Settings:
    """Return the cached Settings instance (singleton for the process)."""
    return Settings()
