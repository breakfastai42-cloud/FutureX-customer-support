"""
Humanizer — make AI replies feel like a real person is typing.

Features:
  - Realistic typing simulation (scales with message length)
  - Random micro-pauses before sending (feels natural, not instant)
  - Message debouncing: waits for user to finish typing multiple messages
  - Occasional "read" delay before showing typing indicator
"""
import asyncio
import random
from collections.abc import Awaitable, Callable

from telethon import TelegramClient, hints


class MessageDebouncer:
    """
    Coalesce rapid-fire messages from one user into a single question.
    Waits `delay_seconds` after the last message before triggering the callback.
    This prevents the bot from answering each sentence of a multi-line question separately.
    """

    def __init__(self, delay_seconds: float) -> None:
        self.delay_seconds = delay_seconds
        self._messages: dict[int, list[tuple[str, int]]] = {}
        self._tasks: dict[int, asyncio.Task[None]] = {}
        self._lock = asyncio.Lock()

    async def add(
        self,
        chat_id: int,
        message: str,
        conversation_id: int,
        callback: Callable[[int, str, int], Awaitable[None]],
    ) -> None:
        async with self._lock:
            self._messages.setdefault(chat_id, []).append((message, conversation_id))
            task = self._tasks.get(chat_id)
            if task is not None:
                task.cancel()
            self._tasks[chat_id] = asyncio.create_task(
                self._flush_after_delay(chat_id, callback)
            )

    async def _flush_after_delay(
        self,
        chat_id: int,
        callback: Callable[[int, str, int], Awaitable[None]],
    ) -> None:
        try:
            await asyncio.sleep(self.delay_seconds)
            async with self._lock:
                messages = self._messages.pop(chat_id, [])
                self._tasks.pop(chat_id, None)
            if messages:
                combined = "\n".join(message for message, _ in messages)
                await callback(chat_id, combined, messages[0][1])
        except asyncio.CancelledError:
            return

    async def close(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        self._messages.clear()


async def simulate_typing(
    client: TelegramClient, chat_id: hints.EntityLike, text: str
) -> None:
    """
    Show a realistic 'typing...' indicator before sending.

    Strategy:
      1. Short random pause (0.5–1.5 s) — simulates person reading the message
      2. Typing action shown for duration proportional to message length
         (minimum 1.5 s, maximum 10 s — a real person doesn't type > 10 s)
    """
    # Step 1: "reading" pause — person reads before they start typing
    reading_pause = random.uniform(0.5, 1.8)
    await asyncio.sleep(reading_pause)

    # Step 2: Typing duration scaled to word count (avg ~40 wpm for a phone)
    word_count = len(text.split())
    typing_seconds = min(10.0, max(1.5, word_count / 5.0 + random.uniform(0.5, 1.5)))

    async with client.action(chat_id, "typing"):
        await asyncio.sleep(typing_seconds)
