"""
FutureX Education AI Support Bot — entry point.
Starts the Telethon userbot + FastAPI admin dashboard concurrently.
"""
import asyncio
import logging
from pathlib import Path
import sys
from typing import Any

import uvicorn
import yaml
from telethon import TelegramClient
from telethon.sessions import StringSession

from admin_panel.api import create_app
from config.settings import get_settings
from core.anti_hallucination import AntiHallucination
from core.learning_pipeline import LearningPipeline
from core.llm_client import LLMClient
from core.rag_engine import RAGEngine
from database.db import Database
from telegram_client.userbot import UserBot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


def load_persona(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        persona = yaml.safe_load(fh)
    if not isinstance(persona, dict):
        raise ValueError(f"Persona configuration must be a YAML object: {path}")
    return persona


async def run() -> None:
    settings = get_settings()

    # ── Validate required credentials ──────────────────────────────────────
    if settings.telegram_api_id <= 0 or not settings.telegram_api_hash.get_secret_value():
        raise RuntimeError(
            "TELEGRAM_API_ID and TELEGRAM_API_HASH are required.\n"
            "Get them from https://my.telegram.org → API development tools."
        )

    admin_password = settings.admin_password.get_secret_value()
    if len(admin_password) < 8:
        raise RuntimeError(
            "ADMIN_PASSWORD must be at least 8 characters.\n"
            "Set it in your .env file or Render environment variables."
        )

    if settings.llm_provider == "openai":
        provider_key = settings.openai_api_key.get_secret_value()
    else:
        google_keys = (
            settings.google_api_key,
            settings.google_api_key2,
            settings.google_api_key3,
            settings.google_api_key4,
            settings.google_api_key5,
        )
        provider_key = next(
            (key.get_secret_value() for key in google_keys if key.get_secret_value()),
            "",
        )
    if not provider_key:
        raise RuntimeError(
            f"LLM_PROVIDER is set to '{settings.llm_provider}' but the matching API key is empty.\n"
            f"Set OPENAI_API_KEY or at least one of GOOGLE_API_KEY through GOOGLE_API_KEY5."
        )

    logger.info("Starting FutureX Education AI Support Bot...")
    logger.info("LLM provider: %s | Approval mode: %s", settings.llm_provider, settings.approval_required)

    # ── Initialise components ──────────────────────────────────────────────
    database_url = settings.database_url.get_secret_value().strip() or None
    database = Database(settings.database_path, database_url)
    await database.initialize()
    logger.info(
        "Relational database backend: %s",
        "PostgreSQL" if database_url else "SQLite",
    )

    llm = LLMClient(settings)
    rag = RAGEngine(settings.chroma_path, llm, database=database)
    restored_data = await rag.sync_persistent_data()
    logger.info(
        "Durable RAG data synced to Chroma: knowledge_sources=%d style_examples=%d "
        "migrated_local_records=%d",
        restored_data["knowledge_sources"],
        restored_data["style_examples"],
        restored_data["migrated_local_data"],
    )
    synced_sources = await rag.sync_knowledge_directory(
        Path(__file__).parent / "knowledge_base_ready"
    )
    logger.info(
        "Starter knowledge base synchronized; %s source(s) added or updated",
        synced_sources,
    )
    persona = load_persona(Path(__file__).parent / "config" / "persona.yaml")

    responder = AntiHallucination(
        llm,
        rag,
        persona,
        settings.min_retrieval_similarity,
        settings.max_context_chunks,
    )
    learning = LearningPipeline(database, rag)

    # ── Telegram client ────────────────────────────────────────────────────
    settings.telegram_session_path.parent.mkdir(parents=True, exist_ok=True)
    session_string = settings.telegram_session_string.get_secret_value().strip()
    session = StringSession(session_string) if session_string else str(settings.telegram_session_path)
    client = TelegramClient(
        session,
        settings.telegram_api_id,
        settings.telegram_api_hash.get_secret_value(),
    )

    userbot = UserBot(client, settings, database, learning, responder, persona)

    # ── Admin dashboard ────────────────────────────────────────────────────
    app = create_app(settings, database, rag, learning, userbot)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=settings.admin_host,
            port=settings.admin_port,
            log_level="warning",   # reduce noise in production logs
        )
    )

    logger.info("Admin dashboard will be at http://%s:%s/", settings.admin_host, settings.admin_port)

    try:
        await client.connect()
        if not await client.is_user_authorized() and not sys.stdin.isatty():
            raise RuntimeError(
                "Telegram is not authorized and this service has no interactive console. "
                "Generate a TELEGRAM_SESSION_STRING on your PC and add it to Render."
            )
        await client.start(phone=settings.telegram_phone or None)
        me = await client.get_me()
        logger.info(
            "✅ Connected as: %s %s (@%s)",
            getattr(me, "first_name", ""),
            getattr(me, "last_name", "") or "",
            getattr(me, "username", "") or "no_username",
        )
        logger.info(
            "✅ Unknown questions will be reported to Saved Messages (and %s if set)",
            settings.telegram_admin_chat_id or "no extra target",
        )
        userbot.register_handlers()
        logger.info("✅ FutureX AI Support Bot is running. Listening for messages...")
        await asyncio.gather(client.run_until_disconnected(), server.serve())
    finally:
        server.should_exit = True
        await userbot.close()
        await client.disconnect()
        await llm.close()
        await database.close()
        logger.info("Bot shut down cleanly.")


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        logger.info("Shutdown requested by operator.")
