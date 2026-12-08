import asyncio
import unittest

from telegram_client.humanizer import MessageDebouncer


class MessageDebouncerTests(unittest.IsolatedAsyncioTestCase):
    async def test_coalesces_messages_and_preserves_history_cutoff(self) -> None:
        debouncer = MessageDebouncer(0.01)
        completed = asyncio.Event()
        calls: list[tuple[int, str, int]] = []

        async def callback(chat_id: int, text: str, history_before_id: int) -> None:
            calls.append((chat_id, text, history_before_id))
            completed.set()

        await debouncer.add(123, "Memezgeb", 50, callback)
        await debouncer.add(123, "felge neber", 51, callback)
        await asyncio.wait_for(completed.wait(), timeout=1)

        self.assertEqual(calls, [(123, "Memezgeb\nfelge neber", 50)])
        await debouncer.close()

    async def test_debounces_each_chat_independently(self) -> None:
        debouncer = MessageDebouncer(0.01)
        completed = asyncio.Event()
        calls: list[tuple[int, str, int]] = []

        async def callback(chat_id: int, text: str, history_before_id: int) -> None:
            calls.append((chat_id, text, history_before_id))
            if len(calls) == 2:
                completed.set()

        await debouncer.add(123, "first", 10, callback)
        await debouncer.add(456, "other chat", 20, callback)
        await asyncio.wait_for(completed.wait(), timeout=1)

        self.assertCountEqual(calls, [(123, "first", 10), (456, "other chat", 20)])
        await debouncer.close()


if __name__ == "__main__":
    unittest.main()
