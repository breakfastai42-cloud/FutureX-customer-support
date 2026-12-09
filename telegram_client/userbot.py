"""
UserBot — FutureX Education AI Customer Support
Telethon userbot that acts as a real person responding to incoming DMs.

Behavior:
 - Answers every private message using the RAG knowledge base + LLM
 - If the AI is CONFIDENT → reply naturally (simulating a real person typing)
 - If the AI does NOT KNOW → send a configured holding reply and report to admin
   via Saved Messages with full details
 - If the human (account owner) sends a manual reply → AI pauses for that
   chat for the configured cooldown
 - Approval mode (optional): staff must approve drafts before they are sent
"""
import asyncio
import hashlib
import hmac
import logging
import random
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from telethon import TelegramClient, events, hints

from config.settings import Settings
from core.anti_hallucination import AntiHallucination
from core.learning_pipeline import LearningPipeline
from database.db import Database
from telegram_client.humanizer import MessageDebouncer, simulate_typing

logger = logging.getLogger(__name__)

_MAX_CONSECUTIVE_CLARIFICATIONS = 2


class UserBot:
    def __init__(
        self,
        client: TelegramClient,
        settings: Settings,
        database: Database,
        learning: LearningPipeline,
        responder: AntiHallucination,
        persona: dict[str, Any],
    ) -> None:
        self.client = client
        self.settings = settings
        self.database = database
        self.learning = learning
        self.responder = responder
        self.persona = persona
        self.debouncer = MessageDebouncer(settings.debounce_seconds)
        self._chat_entities: dict[int, hints.EntityLike] = {}
        self._chat_processing_locks: dict[int, asyncio.Lock] = {}
        self._managed_outgoing: dict[tuple[int, str], datetime] = {}
        self._analytics_ingest_url: str | None = None
        self._analytics_http: httpx.AsyncClient | None = None
        analytics_url = (settings.analytics_ingest_url or "").strip()
        analytics_token = settings.analytics_ingest_token.get_secret_value()
        if not analytics_url and not analytics_token:
            logger.info(
                "Student analytics ingestion disabled reason=not_configured"
            )
        elif not analytics_url:
            logger.warning(
                "Student analytics ingestion disabled reason=missing_ANALYTICS_INGEST_URL"
            )
        elif not analytics_token:
            logger.warning(
                "Student analytics ingestion disabled reason=missing_ANALYTICS_INGEST_TOKEN"
            )
        else:
            try:
                parsed_analytics_url = httpx.URL(analytics_url)
            except httpx.InvalidURL:
                parsed_analytics_url = None
            if (
                parsed_analytics_url is None
                or parsed_analytics_url.scheme not in {"http", "https"}
                or not parsed_analytics_url.host
                or parsed_analytics_url.path != "/api/questions"
                or parsed_analytics_url.query
                or parsed_analytics_url.fragment
                or parsed_analytics_url.username
                or parsed_analytics_url.password
            ):
                logger.warning(
                    "Student analytics ingestion disabled reason=invalid_ANALYTICS_INGEST_URL "
                    "expected_path=/api/questions"
                )
            else:
                self._analytics_ingest_url = str(parsed_analytics_url)
                self._analytics_http = httpx.AsyncClient(timeout=5.0)
                logger.info(
                    "Student analytics ingestion enabled endpoint_path=/api/questions "
                    "bearer_token=configured"
                )
        # Cache own user ID so we can send to Saved Messages
        self._own_id: int | None = None

    # ─────────────────────────────────────────────────────────────
    # Startup
    # ─────────────────────────────────────────────────────────────

    def register_handlers(self) -> None:
        self.client.add_event_handler(
            self.on_incoming, events.NewMessage(incoming=True)
        )
        self.client.add_event_handler(
            self.on_outgoing, events.NewMessage(outgoing=True)
        )

    async def _get_own_id(self) -> int:
        """Cache and return the Telegram user ID of the connected account."""
        if self._own_id is None:
            me = await self.client.get_me()
            self._own_id = me.id  # type: ignore[union-attr]
        return self._own_id  # type: ignore[return-value]

    # ─────────────────────────────────────────────────────────────
    # Incoming messages
    # ─────────────────────────────────────────────────────────────

    async def on_incoming(self, event: events.NewMessage.Event) -> None:
        """Handle every private message received by the account."""
        if not event.is_private or event.chat_id is None:
            return
        # Ignore messages coming from ourselves (Saved Messages echo)
        own_id = await self._get_own_id()
        if event.chat_id == own_id:
            return

        text = (event.raw_text or "").strip()
        if not text:
            return  # Ignore media/stickers/files with no caption

        chat_id = event.chat_id
        input_chat = await event.get_input_chat()
        if input_chat is None:
            logger.error("Could not resolve Telegram input entity for chat %s", chat_id)
            return
        self._chat_entities[chat_id] = input_chat
        conversation_id = await self.learning.record_incoming_message(
            chat_id,
            event.id,
            text,
        )
        if conversation_id is None:
            logger.info(
                "Ignoring duplicate Telegram message %s from chat %s",
                event.id,
                chat_id,
            )
            return
        logger.info("Received customer message event for chat %s", chat_id)

        # Mark as read immediately (looks natural)
        try:
            await self.client.send_read_acknowledge(input_chat)
        except Exception:
            pass

        pause_reason = await self._get_pause_reason(chat_id)
        if pause_reason:
            logger.info(
                "Chat %s is paused reason=%s, skipping AI",
                chat_id,
                pause_reason,
            )
            return

        # Debounce: wait for the user to finish typing multiple messages
        await self.debouncer.add(
            chat_id,
            text,
            conversation_id,
            self.process_message,
        )

    # ─────────────────────────────────────────────────────────────
    # Core processing
    # ─────────────────────────────────────────────────────────────

    async def process_message(
        self,
        chat_id: int,
        question: str,
        history_before_id: int | None = None,
    ) -> None:
        lock = self._chat_processing_locks.get(chat_id)
        if lock is None:
            lock = self._chat_processing_locks[chat_id] = asyncio.Lock()
        async with lock:
            await self._process_message_locked(chat_id, question, history_before_id)

    async def _process_message_locked(
        self,
        chat_id: int,
        question: str,
        history_before_id: int | None,
    ) -> None:
        """
        Decide what to do with the batched customer message.

        If CONFIDENT  → reply naturally
        If UNKNOWN    → send a holding reply and report to admin
        If ERROR      → send a safe holding reply and report to admin
        """
        pause_reason = await self._get_pause_reason(chat_id)
        if pause_reason:
            logger.info(
                "Skipping AI for paused chat %s reason=%s",
                chat_id,
                pause_reason,
            )
            return

        try:
            opening = not await self.database.has_outgoing_message(chat_id)
            conversation_history = await self.database.get_recent_messages(
                chat_id,
                before_id=history_before_id,
                limit=8,
            )

            try:
                decision = await self.responder.answer(
                    question,
                    opening=opening,
                    conversation_history=conversation_history,
                )
            except Exception:
                pause_reason = await self._get_pause_reason(chat_id)
                if pause_reason:
                    logger.info(
                        "Discarding failed AI result for chat %s reason=%s",
                        chat_id,
                        pause_reason,
                    )
                    return
                logger.warning(
                    "Chat %s turn outcome=escalate reason=llm_or_rag_error",
                    chat_id,
                )
                logger.exception("LLM/RAG service failed for chat %s", chat_id)
                await self._track_question(
                    chat_id,
                    question,
                    is_answered=False,
                    answer_summary="escalate: llm_or_rag_error",
                    is_flagged=True,
                )
                await self._report_unknown(
                    chat_id,
                    question,
                    reason="⚠️ AI service error — could not generate a response.",
                    holding_message=self.responder.fallback(
                        self.responder.language_for(question)
                    ),
                )
                return

            pause_reason = await self._get_pause_reason(chat_id)
            if pause_reason:
                logger.info(
                    "Discarding AI result for chat %s reason=%s",
                    chat_id,
                    pause_reason,
                )
                return

            outcome = getattr(decision, "outcome", None)
            if decision.escalate:
                outcome = "escalate"
            elif outcome not in {"answer", "clarify", "escalate"}:
                outcome = "answer"
            reason = getattr(decision, "reason", "") or {
                "answer": "grounded_response",
                "clarify": "intent_unclear",
                "escalate": "grounding_or_scope_check_failed",
            }[outcome]

            if outcome == "clarify":
                clarification_count = await self.database.get_clarification_count(chat_id)
                if clarification_count >= _MAX_CONSECUTIVE_CLARIFICATIONS:
                    logger.info(
                        "Chat %s turn outcome=escalate reason=clarification_limit count=%d",
                        chat_id,
                        clarification_count + 1,
                    )
                    await self._track_question(
                        chat_id,
                        question,
                        is_answered=False,
                        answer_summary="escalate: clarification_limit",
                        is_flagged=True,
                    )
                    await self._report_unknown(
                        chat_id,
                        question,
                        reason="Repeated clarification limit reached.",
                        holding_message=self.responder.fallback(decision.language),
                    )
                    return

                sent = await self._send_ai(
                    chat_id,
                    decision.answer,
                    skip_if_paused=True,
                )
                if not sent:
                    return
                clarification_count = await self.database.increment_clarification_count(
                    chat_id
                )
                logger.info(
                    "Chat %s turn outcome=clarify reason=%s count=%d",
                    chat_id,
                    reason,
                    clarification_count,
                )
                await self._track_question(
                    chat_id,
                    question,
                    is_answered=False,
                    answer_summary=f"clarify: {decision.answer}",
                    is_flagged=False,
                )
                return

            if outcome == "escalate" or decision.escalate:
                logger.info(
                    "Chat %s turn outcome=escalate reason=%s",
                    chat_id,
                    reason,
                )
                # AI does NOT know the answer → send a holding reply and report admin
                await self._track_question(
                    chat_id,
                    question,
                    is_answered=False,
                    answer_summary=f"escalate: {reason}",
                    is_flagged=True,
                )
                await self._report_unknown(
                    chat_id,
                    question,
                    reason=decision.reason or "Grounding or scope validation failed.",
                    holding_message=decision.answer,
                )
                return

            logger.info(
                "Chat %s turn outcome=answer reason=%s",
                chat_id,
                reason,
            )
            if self.settings.approval_required:
                # Staff-approval mode: queue draft in dashboard, notify admin
                feedback_id = await self.database.add_feedback(
                    chat_id, question, decision.answer
                )
                await self._track_question(chat_id, question, is_answered=False)
                await self._notify_saved_messages(
                    f"📝 *Draft #{feedback_id}* waiting for approval\n\n"
                    f"💬 Chat ID: `{chat_id}`\n"
                    f"❓ Customer: {question}\n\n"
                    f"🤖 Suggested reply:\n{decision.answer}\n\n"
                    f"➡️ Approve in the admin dashboard to send."
                )
                return

            # Fully automated — send the reply
            sent = await self._send_ai(
                chat_id,
                decision.answer,
                skip_if_paused=True,
            )
            if not sent:
                return
            await self.database.reset_clarification_count(chat_id)
            await self._track_question(
                chat_id,
                question,
                is_answered=True,
                answer_summary=decision.answer,
            )
            logger.info(
                "AI replied to chat %s in language %s",
                chat_id,
                decision.language,
            )

        except Exception:
            logger.exception("Unexpected error processing chat %s", chat_id)

    async def _get_pause_reason(self, chat_id: int) -> str | None:
        get_pause_reason = getattr(self.database, "get_pause_reason", None)
        if get_pause_reason is not None:
            return await get_pause_reason(chat_id)
        return "paused" if await self.database.is_paused(chat_id) else None

    # ─────────────────────────────────────────────────────────────
    # Sending helpers
    # ─────────────────────────────────────────────────────────────

    async def _send_ai(
        self,
        chat_id: int,
        text: str,
        *,
        skip_if_paused: bool = False,
    ) -> bool:
        """Send an AI-generated reply, simulating realistic human typing."""
        chat = self._chat_entities.get(chat_id, chat_id)
        await simulate_typing(self.client, chat, text)
        pause_reason = (
            await self._get_pause_reason(chat_id) if skip_if_paused else None
        )
        if pause_reason:
            logger.info(
                "Discarding AI reply to chat %s reason=%s during typing",
                chat_id,
                pause_reason,
            )
            return False
        marker = (chat_id, text)
        self._managed_outgoing[marker] = datetime.now(timezone.utc) + timedelta(seconds=15)
        await self.client.send_message(chat, text)
        await self.learning.log_message(chat_id, "outgoing", text)
        logger.info("Telegram reply sent to chat %s", chat_id)
        return True

    async def send_staff_reply(self, chat_id: int, text: str) -> None:
        """Send a staff-approved reply from the admin dashboard."""
        chat = self._chat_entities.get(chat_id, chat_id)
        marker = (chat_id, text)
        self._managed_outgoing[marker] = datetime.now(timezone.utc) + timedelta(seconds=15)
        await self.client.send_message(chat, text)
        await self.learning.log_message(chat_id, "outgoing", text)
        await self.learning.record_human_outgoing(
            chat_id,
            text,
            self.settings.human_takeover_cooldown_minutes,
        )
        await self._resolve_analytics_question(chat_id, text)

    async def _track_question(
        self,
        chat_id: int,
        question: str,
        *,
        is_answered: bool,
        answer_summary: str | None = None,
        is_flagged: bool = False,
    ) -> None:
        analytics_http = self._analytics_http
        analytics_url = self._analytics_ingest_url
        if analytics_http is None or analytics_url is None:
            return
        token = self.settings.analytics_ingest_token.get_secret_value()
        student_id = hmac.new(
            token.encode("utf-8"),
            str(chat_id).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        try:
            result = await analytics_http.post(
                analytics_url,
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "student_id": student_id,
                    "question_text": question[:10_000],
                    "topic_category": "Uncategorized",
                    "ai_answer_summary": answer_summary,
                    "is_answered": is_answered,
                    "is_flagged": is_flagged,
                    "source_message_id": str(uuid.uuid4()),
                },
            )
            result.raise_for_status()
            logger.info(
                "Student analytics ingestion succeeded status=%d",
                result.status_code,
            )
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "Student analytics ingestion failed status=%d",
                exc.response.status_code,
            )
        except httpx.RequestError as exc:
            logger.warning(
                "Student analytics ingestion failed network_error=%s",
                type(exc).__name__,
            )
        except httpx.HTTPError as exc:
            logger.warning(
                "Student analytics ingestion failed error_type=%s",
                type(exc).__name__,
            )

    async def _resolve_analytics_question(self, chat_id: int, answer: str) -> None:
        analytics_http = self._analytics_http
        analytics_url = self._analytics_ingest_url
        if analytics_http is None or analytics_url is None:
            return
        token = self.settings.analytics_ingest_token.get_secret_value()
        student_id = hmac.new(
            token.encode("utf-8"),
            str(chat_id).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        try:
            result = await analytics_http.post(
                f"{analytics_url}?action=resolve",
                headers={"Authorization": f"Bearer {token}"},
                json={"student_id": student_id, "answer_summary": answer[:5_000]},
            )
            result.raise_for_status()
            logger.info(
                "Student analytics resolution succeeded status=%d",
                result.status_code,
            )
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "Student analytics resolution failed status=%d",
                exc.response.status_code,
            )
        except httpx.RequestError as exc:
            logger.warning(
                "Student analytics resolution failed network_error=%s",
                type(exc).__name__,
            )
        except httpx.HTTPError as exc:
            logger.warning(
                "Student analytics resolution failed error_type=%s",
                type(exc).__name__,
            )

    # ─────────────────────────────────────────────────────────────
    # Admin notifications — always go to Saved Messages
    # ─────────────────────────────────────────────────────────────

    async def _report_unknown(
        self,
        chat_id: int,
        question: str,
        reason: str | None,
        holding_message: str | None = None,
    ) -> None:
        """
        Pause the chat, send a safe holding reply, and notify admin via Saved Messages.
        """
        # Log the escalation in the database
        escalation_id = await self.database.create_escalation(chat_id, question)

        holding_sent = False
        if holding_message:
            holding_sent = await self._send_holding_message(chat_id, holding_message)

        # Get sender info if possible
        try:
            chat = self._chat_entities.get(chat_id, chat_id)
            entity = await self.client.get_entity(chat)
            name = getattr(entity, "first_name", "") or ""
            last = getattr(entity, "last_name", "") or ""
            username = getattr(entity, "username", "") or ""
            sender_info = f"{name} {last}".strip()
            if username:
                sender_info += f" (@{username})"
            if not sender_info:
                sender_info = str(chat_id)
        except Exception:
            sender_info = str(chat_id)

        reason_line = f"\n⚠️ Reason: {reason}" if reason else ""
        follow_up = (
            "ℹ️ A holding message was sent. Please follow up manually or add this topic "
            "to the knowledge base."
            if holding_sent
            else "⚠️ No holding message was sent. Please reply manually and add this topic "
            "to the knowledge base."
        )
        report = (
            f"🔔 *Unknown Question — Manual Reply Needed*\n\n"
            f"👤 From: {sender_info}\n"
            f"🆔 Chat ID: `{chat_id}`\n"
            f"📋 Escalation #: {escalation_id}{reason_line}\n\n"
            f"❓ Message:\n{question}\n\n"
            f"{follow_up}"
        )
        await self._notify_saved_messages(report)
        logger.info(
            "Escalated chat %s as #%s; holding reply sent: %s",
            chat_id,
            escalation_id,
            holding_sent,
        )

    async def _send_holding_message(self, chat_id: int, text: str) -> bool:
        if not text:
            logger.error("No holding message configured for chat %s", chat_id)
            return False
        try:
            await self._send_ai(chat_id, text)
            return True
        except Exception:
            logger.exception("Failed to send holding message to chat %s", chat_id)
            return False

    async def _notify_saved_messages(self, text: str) -> None:
        """
        Send a notification to Saved Messages (the account's own chat).
        This is the admin's primary alert channel.
        Falls back to TELEGRAM_ADMIN_CHAT_ID if set.
        """
        # Primary: Saved Messages (chat with yourself)
        try:
            own_id = await self._get_own_id()
            await self.client.send_message(own_id, text, parse_mode="md")
        except Exception:
            logger.exception("Failed to send to Saved Messages")

        # Secondary fallback: configured admin chat/group
        configured_id = self.settings.telegram_admin_chat_id
        if configured_id:
            target: str | int = (
                int(configured_id)
                if configured_id.lstrip("-").isdigit()
                else configured_id
            )
            try:
                await self.client.send_message(target, text, parse_mode="md")
            except Exception:
                logger.exception("Failed to notify admin chat %s", target)

    # ─────────────────────────────────────────────────────────────
    # Outgoing messages (human takeover detection)
    # ─────────────────────────────────────────────────────────────

    async def on_outgoing(self, event: events.NewMessage.Event) -> None:
        """
        Detect when the account owner sends a manual message.
        Pause the AI for that chat for the configured cooldown period.
        """
        if not event.is_private or event.chat_id is None:
            return

        # Ignore Saved Messages
        own_id = await self._get_own_id()
        if event.chat_id == own_id:
            return

        text = (event.raw_text or "").strip()
        if not text:
            return

        marker = (event.chat_id, text)
        now = datetime.now(timezone.utc)

        # Clean expired markers
        self._managed_outgoing = {
            key: exp for key, exp in self._managed_outgoing.items() if exp > now
        }

        expires_at = self._managed_outgoing.pop(marker, None)
        if expires_at is not None:
            # This was an AI-generated message we already tracked — not a human reply
            return

        # It's a human (staff) message — log and pause AI
        await self.learning.log_message(event.chat_id, "outgoing", text)
        try:
            await self.learning.record_human_outgoing(
                event.chat_id,
                text,
                self.settings.human_takeover_cooldown_minutes,
            )
            await self._resolve_analytics_question(event.chat_id, text)
            logger.info(
                "Human takeover detected for chat %s — AI paused for %d min",
                event.chat_id,
                self.settings.human_takeover_cooldown_minutes,
            )
        except Exception:
            logger.exception("Could not record human takeover for chat %s", event.chat_id)

    # ─────────────────────────────────────────────────────────────
    # Cleanup
    # ─────────────────────────────────────────────────────────────

    async def close(self) -> None:
        await self.debouncer.close()
        if self._analytics_http is not None:
            await self._analytics_http.aclose()
