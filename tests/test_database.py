import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from database.db import Database, utc_now


class DatabaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Database(Path(self.temp_dir.name) / "test.sqlite3")
        await self.database.initialize()

    async def asyncTearDown(self) -> None:
        self.temp_dir.cleanup()

    async def test_escalation_pauses_chat_until_staff_resumes(self) -> None:
        escalation_id = await self.database.create_escalation(123, "Customer question")

        self.assertGreater(escalation_id, 0)
        self.assertTrue(await self.database.is_paused(123))

        await self.database.resume_chat(123)

        self.assertFalse(await self.database.is_paused(123))

    async def test_expired_human_takeover_pause_is_cleared(self) -> None:
        await self.database.pause_chat(
            456,
            "human_takeover",
            utc_now() - timedelta(seconds=1),
        )

        self.assertFalse(await self.database.is_paused(456))

    async def test_paused_chat_list_excludes_expired_takeovers(self) -> None:
        await self.database.pause_chat(
            456,
            "human_takeover",
            utc_now() - timedelta(seconds=1),
        )
        await self.database.pause_chat(789, "escalation")

        paused = await self.database.list_paused_chats()

        self.assertEqual([item["chat_id"] for item in paused], [789])

    async def test_manual_human_reply_is_recorded_as_approved_feedback(self) -> None:
        await self.database.create_escalation(789, "Customer question")

        await self.database.record_human_outgoing(789, "Verified human answer", 30)

        self.assertTrue(await self.database.is_paused(789))
        feedback = await self.database.list_approved_feedback()
        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0]["answer"], "Verified human answer")


if __name__ == "__main__":
    unittest.main()
