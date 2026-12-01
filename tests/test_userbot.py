import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from telegram_client.userbot import UserBot


class FakeDatabase:
    async def create_escalation(self, chat_id: int, question: str) -> int:
        return 7


class UserBotEscalationTests(unittest.IsolatedAsyncioTestCase):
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
            log_message=AsyncMock(),
        )
        bot.debouncer = SimpleNamespace(add=AsyncMock())
        event = SimpleNamespace(
            is_private=True,
            chat_id=123,
            raw_text="Hello",
            get_input_chat=AsyncMock(return_value=peer),
        )

        await bot.on_incoming(event)

        self.assertIs(bot._chat_entities[123], peer)
        bot.client.send_read_acknowledge.assert_awaited_once_with(peer)

        with patch("telegram_client.userbot.simulate_typing", new_callable=AsyncMock) as typing:
            await bot._send_ai(123, "Hello!")

        typing.assert_awaited_once_with(bot.client, peer, "Hello!")
        bot.client.send_message.assert_awaited_once_with(peer, "Hello!")


if __name__ == "__main__":
    unittest.main()
