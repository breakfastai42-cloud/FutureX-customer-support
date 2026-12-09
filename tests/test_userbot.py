import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from pydantic import SecretStr

from database.db import Database
from telegram_client.userbot import UserBot


def create_processing_bot(database: Database, decision: SimpleNamespace) -> UserBot:
    bot = UserBot.__new__(UserBot)
    bot._chat_processing_locks = {}
    bot._chat_entities = {}
    bot._managed_outgoing = {}
    bot.settings = SimpleNamespace(approval_required=False)
    bot.database = database
    bot.learning = SimpleNamespace(log_message=AsyncMock())
    bot.client = SimpleNamespace(
        get_entity=AsyncMock(
            return_value=SimpleNamespace(
                first_name="Student",
                last_name="",
                username="student",
            )
        )
    )
    bot.responder = SimpleNamespace(
        answer=AsyncMock(return_value=decision),
        fallback=lambda language: "Our team will check.",
    )
    bot._send_ai = AsyncMock(return_value=True)
    bot._send_holding_message = AsyncMock(return_value=True)
    bot._notify_saved_messages = AsyncMock()
    bot._track_question = AsyncMock()
    return bot


class FakeDatabase:
    async def create_escalation(
        self,
        chat_id: int,
        question: str,
        topic_category: str = "General",
    ) -> int:
        return 7


class UserBotEscalationTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def analytics_settings(url: str | None, token: str) -> SimpleNamespace:
        return SimpleNamespace(
            debounce_seconds=0.1,
            analytics_ingest_url=url,
            analytics_ingest_token=SecretStr(token),
        )

    async def test_analytics_ingestion_startup_logs_configuration_without_secrets(self) -> None:
        token = "private-ingest-token"
        url = "https://futurex.example/api/questions"
        settings = self.analytics_settings(url, token)

        with self.assertLogs("telegram_client.userbot", level="INFO") as captured:
            bot = UserBot(
                SimpleNamespace(),
                settings,
                object(),
                object(),
                object(),
                {},
            )

        self.assertIsNotNone(bot._analytics_http)
        log_output = "\n".join(captured.output)
        self.assertIn("Student analytics ingestion enabled", log_output)
        self.assertIn("endpoint_path=/api/questions", log_output)
        self.assertNotIn(token, log_output)
        self.assertNotIn(url, log_output)
        await bot.close()

    async def test_analytics_ingestion_warns_when_token_is_missing(self) -> None:
        settings = self.analytics_settings(
            "https://futurex.example/api/questions",
            "",
        )

        with self.assertLogs("telegram_client.userbot", level="WARNING") as captured:
            bot = UserBot(
                SimpleNamespace(),
                settings,
                object(),
                object(),
                object(),
                {},
            )

        self.assertIsNone(bot._analytics_http)
        self.assertIn(
            "reason=missing_ANALYTICS_INGEST_TOKEN",
            "\n".join(captured.output),
        )
        await bot.close()

    async def test_analytics_http_errors_log_status_or_network_type_without_token(self) -> None:
        token = "private-ingest-token"
        url = "https://futurex.example/api/questions"
        request = httpx.Request("POST", url)
        response = httpx.Response(401, request=request)
        failures = (
            (
                httpx.HTTPStatusError(
                    "Unauthorized",
                    request=request,
                    response=response,
                ),
                "status=401",
            ),
            (
                httpx.ConnectError("Connection refused", request=request),
                "network_error=ConnectError",
            ),
        )

        for error, expected_log in failures:
            with self.subTest(error=type(error).__name__):
                bot = UserBot.__new__(UserBot)
                bot._analytics_http = SimpleNamespace(
                    post=AsyncMock(side_effect=error),
                )
                bot._analytics_ingest_url = url
                bot.settings = self.analytics_settings(url, token)

                with self.assertLogs("telegram_client.userbot", level="WARNING") as captured:
                    await bot._track_question(
                        123,
                        "A customer question",
                        is_answered=False,
                    )

                log_output = "\n".join(captured.output)
                self.assertIn(expected_log, log_output)
                self.assertNotIn(token, log_output)

    async def test_analytics_success_logs_http_status_without_customer_data_or_token(self) -> None:
        token = "private-ingest-token"
        url = "https://futurex.example/api/questions"
        request = httpx.Request("POST", url)
        bot = UserBot.__new__(UserBot)
        bot._analytics_http = SimpleNamespace(
            post=AsyncMock(return_value=httpx.Response(201, request=request)),
        )
        bot._analytics_ingest_url = url
        bot.settings = self.analytics_settings(url, token)

        with self.assertLogs("telegram_client.userbot", level="INFO") as captured:
            await bot._track_question(
                123,
                "Private customer question",
                is_answered=True,
                answer_summary="Private answer",
            )

        log_output = "\n".join(captured.output)
        self.assertIn("Student analytics ingestion succeeded status=201", log_output)
        self.assertNotIn(token, log_output)
        self.assertNotIn("Private customer question", log_output)
        self.assertNotIn("Private answer", log_output)

    async def test_escalation_sends_holding_message_and_notifies_admin(self) -> None:
        bot = UserBot.__new__(UserBot)
        bot.database = FakeDatabase()
        bot.client = SimpleNamespace(
            get_entity=AsyncMock(
                return_value=SimpleNamespace(
                    first_name="Student",
                    last_name="",
                    username="student",
                )
            )
        )
        bot.settings = SimpleNamespace(telegram_admin_chat_id=None)
        bot._send_holding_message = AsyncMock(return_value=True)
        bot._notify_saved_messages = AsyncMock()

        await bot._report_unknown(
            123,
            "How much is the course?",
            reason="AI service error",
            holding_message="I'm checking with the team.",
        )

        bot._send_holding_message.assert_awaited_once_with(
            123, "I'm checking with the team."
        )
        report = bot._notify_saved_messages.await_args.args[0]
        self.assertIn("A holding message was sent", report)

    async def test_incoming_event_peer_is_used_for_reply(self) -> None:
        from telethon.tl.types import InputPeerUser
        from unittest.mock import patch

        peer = InputPeerUser(user_id=123, access_hash=456)
        bot = UserBot.__new__(UserBot)
        bot._chat_entities = {}
        bot._managed_outgoing = {}
        bot._get_own_id = AsyncMock(return_value=999)
        bot.client = SimpleNamespace(
            send_read_acknowledge=AsyncMock(),
            send_message=AsyncMock(),
        )
        bot.database = SimpleNamespace(is_paused=AsyncMock(return_value=False))
        bot.learning = SimpleNamespace(
            record_incoming_message=AsyncMock(return_value=88),
            log_message=AsyncMock(),
        )
        bot.debouncer = SimpleNamespace(add=AsyncMock())
        event = SimpleNamespace(
            is_private=True,
            chat_id=123,
            id=456,
            raw_text="Hello",
            get_input_chat=AsyncMock(return_value=peer),
        )

        await bot.on_incoming(event)

        self.assertIs(bot._chat_entities[123], peer)
        bot.client.send_read_acknowledge.assert_awaited_once_with(peer)
        bot.learning.record_incoming_message.assert_awaited_once_with(123, 456, "Hello")
        bot.debouncer.add.assert_awaited_once_with(123, "Hello", 88, bot.process_message)

        with patch("telegram_client.userbot.simulate_typing", new_callable=AsyncMock) as typing:
            await bot._send_ai(123, "Hello!")

        typing.assert_awaited_once_with(bot.client, peer, "Hello!")
        bot.client.send_message.assert_awaited_once_with(peer, "Hello!")

    async def test_duplicate_incoming_event_is_not_enqueued_twice(self) -> None:
        from telethon.tl.types import InputPeerUser

        peer = InputPeerUser(user_id=123, access_hash=456)
        bot = UserBot.__new__(UserBot)
        bot._chat_entities = {}
        bot._get_own_id = AsyncMock(return_value=999)
        bot.client = SimpleNamespace(send_read_acknowledge=AsyncMock())
        bot.database = SimpleNamespace(is_paused=AsyncMock(return_value=False))
        bot.learning = SimpleNamespace(
            record_incoming_message=AsyncMock(side_effect=[88, None]),
        )
        bot.debouncer = SimpleNamespace(add=AsyncMock())
        event = SimpleNamespace(
            is_private=True,
            chat_id=123,
            id=456,
            raw_text="Hello",
            get_input_chat=AsyncMock(return_value=peer),
        )

        await bot.on_incoming(event)
        await bot.on_incoming(event)

        bot.debouncer.add.assert_awaited_once()
        self.assertEqual(bot.learning.record_incoming_message.await_count, 2)

    async def test_paused_incoming_event_logs_actual_pause_reason(self) -> None:
        from telethon.tl.types import InputPeerUser

        peer = InputPeerUser(user_id=123, access_hash=456)
        bot = UserBot.__new__(UserBot)
        bot._chat_entities = {}
        bot._managed_outgoing = {}
        bot._get_own_id = AsyncMock(return_value=999)
        bot.client = SimpleNamespace(send_read_acknowledge=AsyncMock())
        bot.database = SimpleNamespace(
            get_pause_reason=AsyncMock(return_value="escalation"),
            is_paused=AsyncMock(return_value=True),
        )
        bot.learning = SimpleNamespace(
            record_incoming_message=AsyncMock(return_value=88),
        )
        bot.debouncer = SimpleNamespace(add=AsyncMock())
        event = SimpleNamespace(
            is_private=True,
            chat_id=123,
            id=456,
            raw_text="Hello",
            get_input_chat=AsyncMock(return_value=peer),
        )

        with self.assertLogs("telegram_client.userbot", level="INFO") as captured:
            await bot.on_incoming(event)

        self.assertIn("reason=escalation", "\n".join(captured.output))
        self.assertNotIn("human takeover active", "\n".join(captured.output))
        bot.debouncer.add.assert_not_awaited()

    async def test_slow_processing_is_serialized_per_chat(self) -> None:
        bot = UserBot.__new__(UserBot)
        bot._chat_processing_locks = {}
        bot.settings = SimpleNamespace(approval_required=False)
        bot.database = SimpleNamespace(
            is_paused=AsyncMock(return_value=False),
            has_outgoing_message=AsyncMock(return_value=False),
            get_recent_messages=AsyncMock(return_value=[]),
            reset_clarification_count=AsyncMock(),
        )
        active = 0
        maximum_active = 0

        async def answer(question: str, **kwargs: object) -> SimpleNamespace:
            nonlocal active, maximum_active
            active += 1
            maximum_active = max(maximum_active, active)
            await asyncio.sleep(0.02)
            active -= 1
            return SimpleNamespace(
                answer=f"Answer to {question}",
                escalate=False,
                language="en",
            )

        bot.responder = SimpleNamespace(answer=answer)
        bot._send_ai = AsyncMock()
        bot._track_question = AsyncMock()

        await asyncio.gather(
            bot.process_message(123, "first", 10),
            bot.process_message(123, "second", 11),
        )

        self.assertEqual(maximum_active, 1)
        self.assertEqual(bot._send_ai.await_count, 2)
        self.assertEqual(bot.database.get_recent_messages.await_count, 2)

    async def test_admin_pause_during_llm_call_discards_ai_reply(self) -> None:
        bot = UserBot.__new__(UserBot)
        bot._chat_processing_locks = {}
        bot.settings = SimpleNamespace(approval_required=False)
        bot.database = SimpleNamespace(
            is_paused=AsyncMock(side_effect=[False, True]),
            has_outgoing_message=AsyncMock(return_value=False),
            get_recent_messages=AsyncMock(return_value=[]),
            reset_clarification_count=AsyncMock(),
        )
        bot.responder = SimpleNamespace(
            answer=AsyncMock(
                return_value=SimpleNamespace(
                    answer="Grounded answer",
                    escalate=False,
                    language="en",
                )
            )
        )
        bot._send_ai = AsyncMock()
        bot._track_question = AsyncMock()

        await bot.process_message(123, "Question", 10)

        bot._send_ai.assert_not_awaited()
        bot._track_question.assert_not_awaited()

    async def test_admin_pause_during_typing_prevents_send(self) -> None:
        from unittest.mock import patch

        bot = UserBot.__new__(UserBot)
        bot._chat_entities = {}
        bot._managed_outgoing = {}
        bot.client = SimpleNamespace(send_message=AsyncMock())
        bot.database = SimpleNamespace(
            get_pause_reason=AsyncMock(return_value="admin_paused"),
            is_paused=AsyncMock(return_value=True),
        )
        bot.learning = SimpleNamespace(log_message=AsyncMock())

        with (
            patch("telegram_client.userbot.simulate_typing", new_callable=AsyncMock),
            self.assertLogs("telegram_client.userbot", level="INFO") as captured,
        ):
            sent = await bot._send_ai(123, "Grounded answer", skip_if_paused=True)

        self.assertFalse(sent)
        bot.client.send_message.assert_not_awaited()
        bot.learning.log_message.assert_not_awaited()
        self.assertIn("reason=admin_paused", "\n".join(captured.output))
        self.assertNotIn("human takeover", "\n".join(captured.output))

    async def test_vague_turn_sends_clarification_without_escalating_or_pausing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "test.sqlite3")
            await database.initialize()
            bot = create_processing_bot(
                database,
                SimpleNamespace(
                    answer="Which course or package do you mean?",
                    outcome="clarify",
                    reason="intent_unclear",
                    escalate=False,
                    language="en",
                ),
            )

            await bot.process_message(123, "How much?")

            self.assertEqual(await database.list_escalations(), [])
            self.assertFalse(await database.is_paused(123))
            self.assertEqual(await database.get_clarification_count(123), 0)
            bot._send_ai.assert_awaited_once_with(
                123,
                "Which course or package do you mean?",
                skip_if_paused=True,
            )
            bot._notify_saved_messages.assert_not_awaited()
            bot._track_question.assert_awaited_once()
            self.assertFalse(bot._track_question.await_args.kwargs["is_flagged"])
            self.assertTrue(
                bot._track_question.await_args.kwargs["answer_summary"].startswith(
                    "clarify:"
                )
            )
            await database.close()

    async def test_unsupported_clear_turn_escalates_without_pausing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "test.sqlite3")
            await database.initialize()
            bot = create_processing_bot(
                database,
                SimpleNamespace(
                    answer="Our team will check.",
                    outcome="escalate",
                    reason="llm_returned_escalate",
                    escalate=True,
                    language="en",
                ),
            )

            await bot.process_message(123, "Can you design a logo for me?")

            escalations = await database.list_escalations()
            self.assertEqual(len(escalations), 1)
            self.assertFalse(await database.is_paused(123))
            bot._send_holding_message.assert_awaited_once_with(
                123, "Our team will check."
            )
            bot._notify_saved_messages.assert_awaited_once()
            bot._track_question.assert_awaited_once()
            self.assertTrue(bot._track_question.await_args.kwargs["is_flagged"])
            self.assertTrue(
                bot._track_question.await_args.kwargs["answer_summary"].startswith(
                    "escalate:"
                )
            )
            await database.close()

    async def test_llm_error_escalates_without_pausing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "test.sqlite3")
            await database.initialize()
            bot = create_processing_bot(
                database,
                SimpleNamespace(
                    answer="",
                    outcome="escalate",
                    reason="llm_or_rag_error",
                    escalate=True,
                    language="en",
                ),
            )
            bot.responder.answer.side_effect = RuntimeError("provider unavailable")
            bot.responder.language_for = lambda question: "en"

            await bot.process_message(123, "What are your enrollment requirements?")

            self.assertEqual(len(await database.list_escalations()), 1)
            self.assertFalse(await database.is_paused(123))
            bot._send_holding_message.assert_awaited_once_with(
                123,
                "Our team will check.",
            )
            bot._notify_saved_messages.assert_awaited_once()
            await database.close()

    async def test_repeated_clarifications_never_escalate_or_pause(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "test.sqlite3")
            await database.initialize()
            bot = create_processing_bot(
                database,
                SimpleNamespace(
                    answer="Which course or package do you mean?",
                    outcome="clarify",
                    reason="intent_unclear",
                    escalate=False,
                    language="en",
                ),
            )

            for question in (
                "How much?",
                "ashhjhasahjdaha",
                "Still unclear once more",
            ):
                await bot.process_message(123, question)

            self.assertEqual(await database.list_escalations(), [])
            self.assertFalse(await database.is_paused(123))
            self.assertEqual(bot._send_ai.await_count, 3)
            bot._send_holding_message.assert_not_awaited()
            bot._notify_saved_messages.assert_not_awaited()
            await database.close()

    async def test_manual_telegram_reply_marks_escalation_handled_without_pausing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "test.sqlite3")
            await database.initialize()
            await database.create_escalation(123, "Customer question")
            bot = UserBot.__new__(UserBot)
            bot._managed_outgoing = {}
            bot._analytics_http = None
            bot._analytics_ingest_url = None
            bot.settings = SimpleNamespace(telegram_admin_chat_id=None)
            bot.learning = SimpleNamespace(
                log_message=AsyncMock(),
                record_human_outgoing=AsyncMock(
                    side_effect=database.record_human_outgoing,
                ),
            )
            bot._get_own_id = AsyncMock(return_value=999)
            bot._resolve_analytics_question = AsyncMock()
            event = SimpleNamespace(
                is_private=True,
                chat_id=123,
                raw_text="Verified human answer",
            )

            await bot.on_outgoing(event)

            self.assertFalse(await database.is_paused(123))
            self.assertEqual(await database.list_escalations(), [])
            feedback = await database.list_approved_feedback()
            self.assertEqual(feedback[0]["answer"], "Verified human answer")
            bot.learning.log_message.assert_awaited_once_with(
                123,
                "outgoing",
                "Verified human answer",
            )
            await database.close()

    async def test_per_user_conversation_history_is_isolated_by_chat_id(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Database(Path(temp_dir) / "test.sqlite3")
            await database.initialize()
            await database.log_message(111, "incoming", "I want Grade 11")
            await database.log_message(111, "outgoing", "Sure, Grade 11 is available.")
            await database.log_message(222, "incoming", "Secret chat from another user")
            current_id = await database.record_incoming_message(111, 9001, "how much is it?")

            decision = SimpleNamespace(
                answer="Grade 11 costs 1500 ETB.",
                escalate=False,
                language="en",
                outcome="answer",
                reason="grounded_citations",
                topic_category="Pricing",
            )
            bot = create_processing_bot(database, decision)

            await bot.process_message(111, "how much is it?", history_before_id=current_id)

            bot.responder.answer.assert_awaited_once()
            passed_history = bot.responder.answer.await_args.kwargs["conversation_history"]
            messages = [item["message"] for item in passed_history]
            self.assertEqual(messages, ["I want Grade 11", "Sure, Grade 11 is available."])
            self.assertNotIn("Secret chat from another user", messages)
            self.assertEqual(bot._track_question.await_args.kwargs["topic_category"], "Pricing")
            await database.close()


if __name__ == "__main__":
    unittest.main()
