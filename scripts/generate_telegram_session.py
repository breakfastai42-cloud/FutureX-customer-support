"""Authenticate a Telethon user account locally and print its StringSession."""
import asyncio

from telethon import TelegramClient
from telethon.sessions import StringSession

from config.settings import get_settings


async def main() -> None:
    settings = get_settings()
    api_hash = settings.telegram_api_hash.get_secret_value()
    if settings.telegram_api_id <= 0 or not api_hash:
        raise RuntimeError("Set TELEGRAM_API_ID and TELEGRAM_API_HASH in your local .env first.")

    client = TelegramClient(
        StringSession(),
        settings.telegram_api_id,
        api_hash,
    )
    try:
        await client.start(phone=settings.telegram_phone or None)
        me = await client.get_me()
        username = getattr(me, "username", None)
        print(f"Authenticated as @{username}" if username else "Telegram account authenticated.")
        print("Copy this value directly to Render's TELEGRAM_SESSION_STRING environment variable:")
        print(client.session.save())
    finally:
        await client.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
