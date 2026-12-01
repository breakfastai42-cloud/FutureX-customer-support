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


if __name__ == "__main__":
    unittest.main()
