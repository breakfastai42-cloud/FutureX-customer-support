import sys
import tempfile
import types
import unittest
from datetime import timedelta
from os import environ
from pathlib import Path
from unittest.mock import patch

from config.settings import Settings
from database.db import Database, utc_now


class FakePostgresTransaction:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class FakePostgresConnection:
    def __init__(self) -> None:
        self.executed: list[str] = []
        self.fetches: list[str] = []
        self.next_id = 1
        self.knowledge_sources: dict[str, dict[str, str]] = {}
        self.style_examples: dict[str, dict[str, str]] = {}
        self.metadata: dict[str, str] = {}

    async def execute(self, query: str, *args: object) -> str:
        self.executed.append(query)
        normalized = query.strip().casefold()
        if normalized.startswith("insert into knowledge_sources"):
            source_id, title, content, updated_at = args
            self.knowledge_sources[str(source_id)] = {
                "source_id": str(source_id),
                "title": str(title),
                "content": str(content),
                "updated_at": str(updated_at),
            }
            return "INSERT 0 1"
        if normalized.startswith("delete from knowledge_sources"):
            self.knowledge_sources.pop(str(args[0]), None)
            return "DELETE 1"
        if normalized.startswith("insert into chat_style_examples"):
            example_id, document, created_at = args
            self.style_examples[str(example_id)] = {
                "id": str(example_id),
                "document": str(document),
                "created_at": str(created_at),
            }
            return "INSERT 0 1"
        if normalized.startswith("insert into rag_store_metadata"):
            key, value = args
            self.metadata[str(key)] = str(value)
            return "INSERT 0 1"
        if normalized.startswith("INSERT OR IGNORE".casefold()):
            return "INSERT 0 1"
        return "UPDATE 0"

    async def fetchrow(self, query: str, *args: object) -> dict[str, int]:
        self.executed.append(query)
        row = {"id": self.next_id}
        self.next_id += 1
        return row

    async def fetch(self, query: str, *args: object) -> list[dict[str, str]]:
        self.fetches.append(query)
        normalized = query.casefold()
        if "from knowledge_sources" in normalized:
            return [
                {key: value for key, value in source.items() if key != "updated_at"}
                for source in self.knowledge_sources.values()
            ]
        if "from chat_style_examples" in normalized:
            return [
                {"id": item["id"], "document": item["document"]}
                for item in self.style_examples.values()
            ]
        if "from rag_store_metadata" in normalized:
            value = self.metadata.get(str(args[0]))
            return [{"value": value}] if value is not None else []
        return [{"direction": "incoming", "message": "Eshi mn ladrg ahun"}]

    def transaction(self) -> FakePostgresTransaction:
        return FakePostgresTransaction()


class FakePostgresPool:
    def __init__(self) -> None:
        self.connection = FakePostgresConnection()
        self.closed = False

    def acquire(self) -> "FakePostgresPool":
        return self

    async def __aenter__(self) -> FakePostgresConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    async def close(self) -> None:
        self.closed = True


class DatabaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Database(Path(self.temp_dir.name) / "test.sqlite3")
        await self.database.initialize()

    async def asyncTearDown(self) -> None:
        self.temp_dir.cleanup()

    async def test_escalation_does_not_pause_chat(self) -> None:
        escalation_id = await self.database.create_escalation(123, "Customer question")

        self.assertGreater(escalation_id, 0)
        self.assertFalse(await self.database.is_paused(123))
        self.assertIsNone(await self.database.get_pause_reason(123))

    async def test_expired_human_takeover_pause_is_cleared(self) -> None:
        await self.database.pause_chat(
            456,
            "human_takeover",
            utc_now() - timedelta(seconds=1),
        )

        self.assertFalse(await self.database.is_paused(456))
        self.assertIsNone(await self.database.get_pause_reason(456))

    async def test_paused_chat_list_excludes_expired_takeovers(self) -> None:
        await self.database.pause_chat(
            456,
            "human_takeover",
            utc_now() - timedelta(seconds=1),
        )
        await self.database.pause_chat(789, "escalation")

        paused = await self.database.list_paused_chats()

        self.assertEqual([item["chat_id"] for item in paused], [789])

    async def test_manual_human_reply_is_recorded_without_pausing_chat(self) -> None:
        await self.database.create_escalation(789, "Customer question")

        await self.database.record_human_outgoing(789, "Verified human answer")

        self.assertFalse(await self.database.is_paused(789))
        feedback = await self.database.list_approved_feedback()
        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0]["answer"], "Verified human answer")

    async def test_escalations_and_manual_replies_preserve_explicit_admin_pause(self) -> None:
        await self.database.pause_chat(790, "admin_paused")

        await self.database.create_escalation(790, "Customer question")
        await self.database.record_human_outgoing(790, "Verified human answer")

        self.assertEqual(await self.database.get_pause_reason(790), "admin_paused")

    async def test_startup_clears_legacy_automatic_pauses_only(self) -> None:
        await self.database.pause_chat(101, "escalation")
        await self.database.pause_chat(102, "human_takeover")
        await self.database.pause_chat(103, "admin_paused")

        await self.database.close()
        await self.database.initialize()

        self.assertFalse(await self.database.is_paused(101))
        self.assertFalse(await self.database.is_paused(102))
        self.assertEqual(await self.database.get_pause_reason(103), "admin_paused")

    async def test_duplicate_telegram_message_is_recorded_only_once(self) -> None:
        first_id = await self.database.record_incoming_message(
            321,
            9876,
            "Memezgeb felge neber",
        )

        duplicate_id = await self.database.record_incoming_message(
            321,
            9876,
            "Memezgeb felge neber",
        )

        self.assertIsNotNone(first_id)
        self.assertIsNone(duplicate_id)
        messages = await self.database.get_recent_messages(321)
        self.assertEqual(len(messages), 1)

    async def test_recent_context_is_bounded_before_current_debounced_turn(self) -> None:
        await self.database.record_incoming_message(321, 1, "Memezgeb felge neber")
        await self.database.log_message(321, "outgoing", "Send the receipt to support.")
        current_turn_id = await self.database.record_incoming_message(
            321,
            2,
            "Eshi mn ladrg ahun",
        )

        history = await self.database.get_recent_messages(
            321,
            before_id=current_turn_id,
            limit=8,
        )

        self.assertEqual(
            [(message["direction"], message["message"]) for message in history],
            [
                ("incoming", "Memezgeb felge neber"),
                ("outgoing", "Send the receipt to support."),
            ],
        )

    async def test_clarification_count_caps_and_resets_after_resolution(self) -> None:
        self.assertEqual(await self.database.get_clarification_count(555), 0)
        self.assertEqual(await self.database.increment_clarification_count(555), 1)
        self.assertEqual(await self.database.increment_clarification_count(555), 2)
        self.assertEqual(await self.database.get_clarification_count(555), 2)

        await self.database.reset_clarification_count(555)

        self.assertEqual(await self.database.get_clarification_count(555), 0)

    async def test_postgres_url_initializes_schema_and_uses_persistent_connection(self) -> None:
        pool = FakePostgresPool()

        async def create_pool(**kwargs: object) -> FakePostgresPool:
            self.assertEqual(
                kwargs["dsn"],
                "postgresql://user:secret@db.example/test?sslmode=require",
            )
            return pool

        fake_asyncpg = types.ModuleType("asyncpg")
        fake_asyncpg.create_pool = create_pool  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"asyncpg": fake_asyncpg}):
            database = Database(
                Path("unused.sqlite3"),
                "postgres://user:secret@db.example/test?sslmode=require&channel_binding=require",
            )
            await database.initialize()
            message_id = await database.log_message(321, "incoming", "Eshi mn ladrg ahun")
            history = await database.get_recent_messages(321)
            await database.close()

        self.assertEqual(message_id, 1)
        self.assertEqual(history[0]["message"], "Eshi mn ladrg ahun")
        self.assertTrue(pool.closed)
        self.assertTrue(
            any("CREATE TABLE IF NOT EXISTS conversations" in sql for sql in pool.connection.executed)
        )
        schema = "\n".join(pool.connection.executed)
        for table in ("paused_chats", "escalations", "feedback_logs"):
            self.assertIn(f"CREATE TABLE IF NOT EXISTS {table}", schema)
        self.assertIn("$1", pool.connection.fetches[0])

    async def test_database_url_is_loaded_from_environment(self) -> None:
        database_url = "postgresql://user:password@neon.example/test?sslmode=require"
        with patch.dict(environ, {"DATABASE_URL": database_url}):
            settings = Settings(_env_file=None)

        self.assertEqual(settings.database_url.get_secret_value(), database_url)

    async def test_knowledge_and_style_rows_use_postgres_backend(self) -> None:
        pool = FakePostgresPool()

        async def create_pool(**kwargs: object) -> FakePostgresPool:
            return pool

        fake_asyncpg = types.ModuleType("asyncpg")
        fake_asyncpg.create_pool = create_pool  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"asyncpg": fake_asyncpg}):
            database = Database(Path("unused.sqlite3"), "postgresql://user:secret@db.example/test")
            await database.initialize()
            await database.save_knowledge_source(
                "custom-faq",
                "Registration",
                "Verified registration instructions.",
            )
            await database.save_style_examples(
                [("example-1", "Customer: Hi\nAgent: Hello.")],
            )
            await database.set_rag_store_metadata("chroma_to_relational_v1", "complete")

            knowledge = await database.list_knowledge_sources()
            styles = await database.list_style_examples()
            marker = await database.get_rag_store_metadata("chroma_to_relational_v1")
            await database.close()

        self.assertEqual(
            knowledge,
            [{
                "source_id": "custom-faq",
                "title": "Registration",
                "content": "Verified registration instructions.",
            }],
        )
        self.assertEqual(
            styles,
            [{"id": "example-1", "document": "Customer: Hi\nAgent: Hello."}],
        )
        self.assertEqual(marker, "complete")


if __name__ == "__main__":
    unittest.main()
