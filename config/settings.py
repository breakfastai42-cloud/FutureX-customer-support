from functools import lru_cache
from pathlib import Path
from typing import Literal
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── Telegram user account ─────────────────────────────────────────────────
    telegram_api_id: int = 0
    telegram_api_hash: SecretStr = SecretStr("")
    telegram_phone: str | None = None
    telegram_session_path: Path = Path("data/telegram_session")
    telegram_session_string: SecretStr = SecretStr("")

    # Where to send admin alerts.
    # Leave blank to use Saved Messages only (recommended).
    # Set to a group/channel ID or @username to also forward there.
    telegram_admin_chat_id: str | None = None

    # Optional Neon student-analytics ingestion bridge.
    analytics_ingest_url: str | None = None
    analytics_ingest_token: SecretStr = SecretStr("")

    # ── LLM provider ─────────────────────────────────────────────────────────
    llm_provider: Literal["openai", "google"] = "openai"
    openai_api_key: SecretStr = SecretStr("")
    openai_chat_model: str = "gpt-4o-mini"          # cheaper, still great
    openai_embedding_model: str = "text-embedding-3-small"
    google_api_key: SecretStr = SecretStr("")
    google_api_key2: SecretStr = SecretStr("")
    google_api_key3: SecretStr = SecretStr("")
    google_api_key4: SecretStr = SecretStr("")
    google_api_key5: SecretStr = SecretStr("")
    google_chat_model: str = "gemini-3.6-flash"
    google_chat_fallback_models: str = (
        "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3-flash-preview,gemini-4-hydrogen"
    )
    google_embedding_model: str = "gemini-embedding-001"
    llm_request_timeout_seconds: float = Field(default=20.0, ge=10, le=25)
    llm_fallback_budget_seconds: float = Field(default=75.0, ge=10, le=120)

    # ── Local persistence ────────────────────────────────────────────────────
    database_url: SecretStr = SecretStr("")
    database_path: Path = Path("data/customer_service.sqlite3")
    chroma_path: Path = Path("data/chroma")

    # ── Admin dashboard ──────────────────────────────────────────────────────
    admin_username: str = "admin"
    admin_password: SecretStr = SecretStr("")
    admin_host: str = "0.0.0.0"   # 0.0.0.0 for Render; use 127.0.0.1 locally
    admin_port: int = Field(default=8000, ge=1, le=65535)

    # ── Reply behaviour ──────────────────────────────────────────────────────
    # Set to False for fully automatic replies (recommended after testing)
    approval_required: bool = False

    # Seconds to wait after the last message before processing
    # (lets multi-line messages combine into one question)
    debounce_seconds: float = Field(default=4.0, ge=0)

    # Minutes to pause AI after the account owner sends a manual reply
    human_takeover_cooldown_minutes: int = Field(default=30, ge=0)

    # Minimum RAG similarity score to use a knowledge chunk (0–1)
    # Lower = more answers but more risk of hallucination
    # Higher = fewer answers, safer — unknown questions go to Saved Messages
    min_retrieval_similarity: float = Field(default=0.35, ge=0, le=1)

    # Max knowledge chunks to inject into the LLM context
    max_context_chunks: int = Field(default=6, ge=1)

    # Max file size for knowledge uploads (MB)
    max_upload_mb: int = Field(default=10, ge=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
