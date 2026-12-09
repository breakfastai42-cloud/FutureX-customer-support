from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import aiosqlite


POSTGRES_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id BIGSERIAL PRIMARY KEY,
    chat_id BIGINT NOT NULL,
    direction TEXT NOT NULL CHECK(direction IN ('incoming', 'outgoing')),
    message TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversations_chat_time ON conversations(chat_id, created_at);
CREATE TABLE IF NOT EXISTS incoming_message_receipts (
    chat_id BIGINT NOT NULL,
    message_id BIGINT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (chat_id, message_id)
);
CREATE TABLE IF NOT EXISTS clarification_state (
    chat_id BIGINT PRIMARY KEY,
    clarification_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paused_chats (
    chat_id BIGINT PRIMARY KEY,
    reason TEXT NOT NULL,
    paused_until TEXT,
    escalation_id BIGINT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS escalations (
    id BIGSERIAL PRIMARY KEY,
    chat_id BIGINT NOT NULL,
    question TEXT NOT NULL,
    topic_category TEXT NOT NULL DEFAULT 'General',
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    human_reply TEXT
);
CREATE INDEX IF NOT EXISTS idx_escalations_status_time ON escalations(status, created_at);
CREATE TABLE IF NOT EXISTS feedback_logs (
    id BIGSERIAL PRIMARY KEY,
    chat_id BIGINT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    topic_category TEXT NOT NULL DEFAULT 'General',
    approved INTEGER NOT NULL DEFAULT 0,
    added_to_knowledge INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS knowledge_sources (
    source_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_style_examples (
    id TEXT PRIMARY KEY,
    document TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS rag_store_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class _PostgresCursor:
    def __init__(
        self,
        rows: Sequence[Any] = (),
        rowcount: int = 0,
        lastrowid: int | None = None,
    ) -> None:
        self._rows = list(rows)
        self.rowcount = rowcount
        self.lastrowid = lastrowid

    async def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    async def fetchall(self) -> list[Any]:
        return self._rows


class _PostgresConnection:
    _INSERT_ID_TABLES = {"conversations", "escalations", "feedback_logs"}

    def __init__(self, connection: Any) -> None:
        self.connection = connection
        self.row_factory: Any = None

    @staticmethod
    def _query(query: str) -> str:
        index = 0
        converted: list[str] = []
        for character in query:
            if character == "?":
                index += 1
                converted.append(f"${index}")
            else:
                converted.append(character)
        return "".join(converted)

    async def execute(
        self, query: str, parameters: Sequence[Any] = ()
    ) -> _PostgresCursor:
        query = query.strip()
        lowered = query.casefold()
        if lowered.startswith("insert or ignore into "):
            query = query.replace("INSERT OR IGNORE", "INSERT", 1)
            if "on conflict" not in query.casefold():
                query = query.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"
            lowered = query.casefold()

        if lowered.startswith("select "):
            rows = await self.connection.fetch(self._query(query), *parameters)
            return _PostgresCursor(rows, rowcount=len(rows))

        insert_table = None
        if lowered.startswith("insert into "):
            insert_table = lowered.split()[2].split("(")[0]
        if insert_table in self._INSERT_ID_TABLES and "returning " not in lowered:
            query = query.rstrip().rstrip(";") + " RETURNING id"
            row = await self.connection.fetchrow(self._query(query), *parameters)
            lastrowid = int(row["id"]) if row else None
            return _PostgresCursor([row] if row else [], 1 if row else 0, lastrowid)

        status = await self.connection.execute(self._query(query), *parameters)
        try:
            rowcount = int(status.rsplit(" ", 1)[-1])
        except (ValueError, AttributeError):
            rowcount = 0
        return _PostgresCursor(rowcount=rowcount)

    async def commit(self) -> None:
        # The outer connection context commits the Postgres transaction.
        return None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Database:
    def __init__(self, path: Path, database_url: str | None = None) -> None:
        self.path = path
        self.database_url = database_url.strip() if database_url else None
        self._pool: Any = None
        if self.database_url and urlsplit(self.database_url).scheme.casefold() not in {
            "postgres",
            "postgresql",
        }:
            raise ValueError("DATABASE_URL must use a Postgres URL")

    async def initialize(self) -> None:
        if self.database_url:
            import asyncpg

            parts = urlsplit(self.database_url)
            query = urlencode(
                [
                    (key, value)
                    for key, value in parse_qsl(parts.query, keep_blank_values=True)
                    if key.casefold() != "channel_binding"
                ]
            )
            dsn = urlunsplit(
                (
                    "postgresql"
                    if parts.scheme.casefold() == "postgres"
                    else parts.scheme,
                    parts.netloc,
                    parts.path,
                    query,
                    parts.fragment,
                )
            )
            self._pool = await asyncpg.create_pool(dsn=dsn, min_size=1, max_size=5)
            try:
                async with self._pool.acquire() as connection:
                    for statement in POSTGRES_SCHEMA.split(";"):
                        if statement.strip():
                            await connection.execute(statement)
                    await connection.execute(
                        "ALTER TABLE escalations ADD COLUMN IF NOT EXISTS "
                        "topic_category TEXT NOT NULL DEFAULT 'General'"
                    )
                    await connection.execute(
                        "ALTER TABLE feedback_logs ADD COLUMN IF NOT EXISTS "
                        "topic_category TEXT NOT NULL DEFAULT 'General'"
                    )
                    await connection.execute(
                        "DELETE FROM paused_chats "
                        "WHERE reason IN ('escalation', 'human_takeover')"
                    )
            except Exception:
                await self.close()
                raise
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)
        async with self._connect() as db:
            await db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    direction TEXT NOT NULL CHECK(direction IN ('incoming', 'outgoing')),
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_conversations_chat_time
                    ON conversations(chat_id, created_at);
                CREATE TABLE IF NOT EXISTS incoming_message_receipts (
                    chat_id INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (chat_id, message_id)
                );
                CREATE TABLE IF NOT EXISTS clarification_state (
                    chat_id INTEGER PRIMARY KEY,
                    clarification_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS paused_chats (
                    chat_id INTEGER PRIMARY KEY,
                    reason TEXT NOT NULL,
                    paused_until TEXT,
                    escalation_id INTEGER,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS escalations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    question TEXT NOT NULL,
                    topic_category TEXT NOT NULL DEFAULT 'General',
                    status TEXT NOT NULL DEFAULT 'open',
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    human_reply TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_escalations_status_time
                    ON escalations(status, created_at);
                CREATE TABLE IF NOT EXISTS feedback_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    topic_category TEXT NOT NULL DEFAULT 'General',
                    approved INTEGER NOT NULL DEFAULT 0,
                    added_to_knowledge INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS knowledge_sources (
                    source_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_style_examples (
                    id TEXT PRIMARY KEY,
                    document TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rag_store_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            for table_name in ("escalations", "feedback_logs"):
                columns_cursor = await db.execute(f"PRAGMA table_info({table_name})")
                columns = {row[1] for row in await columns_cursor.fetchall()}
                if "topic_category" not in columns:
                    await db.execute(
                        f"ALTER TABLE {table_name} ADD COLUMN topic_category TEXT NOT NULL DEFAULT 'General'"
                    )
            await db.execute(
                "DELETE FROM paused_chats "
                "WHERE reason IN ('escalation', 'human_takeover')"
            )
            await db.commit()

    @asynccontextmanager
    async def _connect(self) -> AsyncIterator[Any]:
        if self.database_url:
            if self._pool is None:
                raise RuntimeError("Database.initialize() must be called before use")
            async with self._pool.acquire() as connection:
                async with connection.transaction():
                    yield _PostgresConnection(connection)
            return
        async with aiosqlite.connect(self.path) as connection:
            yield connection

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def log_message(self, chat_id: int, direction: str, message: str) -> int:
        async with self._connect() as db:
            cursor = await db.execute(
                "INSERT INTO conversations(chat_id, direction, message, created_at) VALUES (?, ?, ?, ?)",
                (chat_id, direction, message, utc_now().isoformat()),
            )
            await db.commit()
            return int(cursor.lastrowid or 0)

    async def record_incoming_message(
        self,
        chat_id: int,
        message_id: int,
        message: str,
    ) -> int | None:
        now = utc_now().isoformat()
        async with self._connect() as db:
            receipt = await db.execute(
                """
                INSERT OR IGNORE INTO incoming_message_receipts(chat_id, message_id, created_at)
                VALUES (?, ?, ?)
                """,
                (chat_id, message_id, now),
            )
            if receipt.rowcount == 0:
                return None
            cursor = await db.execute(
                """
                INSERT INTO conversations(chat_id, direction, message, created_at)
                VALUES (?, 'incoming', ?, ?)
                """,
                (chat_id, message, now),
            )
            await db.commit()
            return int(cursor.lastrowid or 0)

    async def get_recent_messages(
        self,
        chat_id: int,
        *,
        before_id: int | None = None,
        limit: int = 8,
    ) -> list[dict[str, str]]:
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            if before_id is None:
                cursor = await db.execute(
                    """
                    SELECT direction, message, created_at FROM conversations
                    WHERE chat_id=?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (chat_id, limit),
                )
            else:
                cursor = await db.execute(
                    """
                    SELECT direction, message, created_at FROM conversations
                    WHERE chat_id=? AND id<?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (chat_id, before_id, limit),
                )
            rows = await cursor.fetchall()
            return [dict(row) for row in reversed(rows)]

    async def has_outgoing_message(self, chat_id: int) -> bool:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT 1 FROM conversations WHERE chat_id=? AND direction='outgoing' LIMIT 1",
                (chat_id,),
            )
            return await cursor.fetchone() is not None

    async def get_clarification_count(self, chat_id: int) -> int:
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT clarification_count FROM clarification_state WHERE chat_id=?",
                (chat_id,),
            )
            row = await cursor.fetchone()
            return int(row[0]) if row else 0

    async def increment_clarification_count(self, chat_id: int) -> int:
        async with self._connect() as db:
            await db.execute(
                """
                INSERT INTO clarification_state(chat_id, clarification_count, updated_at)
                VALUES (?, 1, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    clarification_count=clarification_state.clarification_count + 1,
                    updated_at=excluded.updated_at
                """,
                (chat_id, utc_now().isoformat()),
            )
            cursor = await db.execute(
                "SELECT clarification_count FROM clarification_state WHERE chat_id=?",
                (chat_id,),
            )
            row = await cursor.fetchone()
            await db.commit()
            return int(row[0])

    async def reset_clarification_count(self, chat_id: int) -> None:
        async with self._connect() as db:
            await db.execute(
                "DELETE FROM clarification_state WHERE chat_id=?",
                (chat_id,),
            )
            await db.commit()

    async def get_pause_reason(self, chat_id: int) -> str | None:
        now = utc_now().isoformat()
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT reason, paused_until FROM paused_chats WHERE chat_id = ?",
                (chat_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            reason, paused_until = row
            if reason == "human_takeover" and paused_until and paused_until <= now:
                await db.execute("DELETE FROM paused_chats WHERE chat_id = ?", (chat_id,))
                await db.commit()
                return None
            return str(reason)

    async def is_paused(self, chat_id: int) -> bool:
        return await self.get_pause_reason(chat_id) is not None

    async def pause_chat(
        self,
        chat_id: int,
        reason: str,
        paused_until: datetime | None = None,
        escalation_id: int | None = None,
    ) -> None:
        async with self._connect() as db:
            await db.execute(
                """
                INSERT INTO paused_chats(chat_id, reason, paused_until, escalation_id, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    reason=excluded.reason,
                    paused_until=excluded.paused_until,
                    escalation_id=excluded.escalation_id,
                    updated_at=excluded.updated_at
                """,
                (
                    chat_id,
                    reason,
                    paused_until.isoformat() if paused_until else None,
                    escalation_id,
                    utc_now().isoformat(),
                ),
            )
            await db.commit()

    async def create_escalation(
        self,
        chat_id: int,
        question: str,
        topic_category: str = "General",
    ) -> int:
        now = utc_now().isoformat()
        category = (topic_category or "").strip() or "General"
        async with self._connect() as db:
            cursor = await db.execute(
                "INSERT INTO escalations(chat_id, question, topic_category, created_at) VALUES (?, ?, ?, ?)",
                (chat_id, question, category, now),
            )
            escalation_id = int(cursor.lastrowid)
            await db.execute(
                "DELETE FROM clarification_state WHERE chat_id=?",
                (chat_id,),
            )
            await db.commit()
            return escalation_id

    async def list_escalations(self) -> list[dict[str, Any]]:
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, chat_id, question, topic_category, status, created_at, resolved_at, human_reply
                FROM escalations WHERE status='open' ORDER BY created_at DESC
                """
            )
            return [dict(row) for row in await cursor.fetchall()]

    async def list_paused_chats(self) -> list[dict[str, Any]]:
        now = utc_now().isoformat()
        async with self._connect() as db:
            await db.execute(
                "DELETE FROM paused_chats WHERE reason='human_takeover' AND paused_until<=?",
                (now,),
            )
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT chat_id, reason, paused_until, escalation_id
                FROM paused_chats ORDER BY updated_at DESC
                """
            )
            rows = [dict(row) for row in await cursor.fetchall()]
            await db.commit()
            return rows

    async def list_feedback(self) -> list[dict[str, Any]]:
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, chat_id, question, answer, topic_category, approved, added_to_knowledge, created_at
                FROM feedback_logs WHERE approved=0 ORDER BY created_at DESC
                """
            )
            return [dict(row) for row in await cursor.fetchall()]

    async def add_feedback(
        self,
        chat_id: int,
        question: str,
        answer: str,
        topic_category: str = "General",
    ) -> int:
        category = (topic_category or "").strip() or "General"
        async with self._connect() as db:
            cursor = await db.execute(
                """
                INSERT INTO feedback_logs(chat_id, question, answer, topic_category, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (chat_id, question, answer, category, utc_now().isoformat()),
            )
            await db.commit()
            return int(cursor.lastrowid)

    async def get_feedback(self, feedback_id: int) -> dict[str, Any]:
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT id, chat_id, question, answer FROM feedback_logs WHERE id=?",
                (feedback_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                raise LookupError(f"Feedback item {feedback_id} does not exist")
            return dict(row)

    async def approve_feedback(self, feedback_id: int, answer: str, add_to_knowledge: bool) -> dict[str, Any]:
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT id, chat_id, question FROM feedback_logs WHERE id=?",
                (feedback_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                raise LookupError(f"Feedback item {feedback_id} does not exist")
            await db.execute(
                """
                UPDATE feedback_logs SET answer=?, approved=1, added_to_knowledge=?
                WHERE id=?
                """,
                (answer, int(add_to_knowledge), feedback_id),
            )
            await db.commit()
            return dict(row)

    async def record_human_reply(self, escalation_id: int, answer: str) -> dict[str, Any]:
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT id, chat_id, question FROM escalations WHERE id=? AND status='open'",
                (escalation_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                raise LookupError(f"Open escalation {escalation_id} does not exist")
            await db.execute(
                """
                UPDATE escalations SET status='handled', resolved_at=?, human_reply=? WHERE id=?
                """,
                (utc_now().isoformat(), answer, escalation_id),
            )
            feedback_cursor = await db.execute(
                """
                INSERT INTO feedback_logs(chat_id, question, answer, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (row["chat_id"], row["question"], answer, utc_now().isoformat()),
            )
            await db.commit()
            result = dict(row)
            result["feedback_id"] = int(feedback_cursor.lastrowid)
            return result

    async def get_open_escalation(self, escalation_id: int) -> dict[str, Any]:
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT id, chat_id, question FROM escalations WHERE id=? AND status='open'",
                (escalation_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                raise LookupError(f"Open escalation {escalation_id} does not exist")
            return dict(row)

    async def record_human_outgoing(
        self,
        chat_id: int,
        answer: str,
    ) -> dict[str, str] | None:
        now = utc_now()
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT id, question FROM escalations WHERE chat_id=? AND status='open' ORDER BY id DESC LIMIT 1",
                (chat_id,),
            )
            escalation = await cursor.fetchone()
            if escalation is not None:
                await db.execute(
                    "UPDATE escalations SET status='handled', resolved_at=?, human_reply=? WHERE id=?",
                    (now.isoformat(), answer, escalation["id"]),
                )
                await db.execute(
                    """
                    INSERT INTO feedback_logs(chat_id, question, answer, approved, created_at)
                    VALUES (?, ?, ?, 1, ?)
                    """,
                    (chat_id, escalation["question"], answer, now.isoformat()),
                )
            await db.execute(
                "DELETE FROM clarification_state WHERE chat_id=?",
                (chat_id,),
            )
            await db.commit()
            return {"question": str(escalation["question"])} if escalation is not None else None

    async def resume_chat(self, chat_id: int) -> None:
        async with self._connect() as db:
            await db.execute("DELETE FROM paused_chats WHERE chat_id=?", (chat_id,))
            await db.execute(
                "DELETE FROM clarification_state WHERE chat_id=?",
                (chat_id,),
            )
            await db.execute(
                """
                UPDATE escalations SET status='reviewed', resolved_at=?
                WHERE chat_id=? AND status='open'
                """,
                (utc_now().isoformat(), chat_id),
            )
            await db.commit()

    async def list_approved_feedback(self) -> list[dict[str, Any]]:
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT id, chat_id, question, answer, created_at
                FROM feedback_logs WHERE approved=1 ORDER BY id
                """
            )
            return [dict(row) for row in await cursor.fetchall()]

    async def save_knowledge_source(
        self,
        source_id: str,
        title: str,
        content: str,
        *,
        overwrite: bool = True,
    ) -> None:
        if overwrite:
            conflict = (
                "DO UPDATE SET title=excluded.title, content=excluded.content, "
                "updated_at=excluded.updated_at"
            )
        else:
            conflict = "DO NOTHING"
        async with self._connect() as db:
            await db.execute(
                f"""
                INSERT INTO knowledge_sources(source_id, title, content, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(source_id) {conflict}
                """,
                (source_id, title, content, utc_now().isoformat()),
            )
            await db.commit()

    async def delete_knowledge_source(self, source_id: str) -> None:
        async with self._connect() as db:
            await db.execute(
                "DELETE FROM knowledge_sources WHERE source_id=?",
                (source_id,),
            )
            await db.commit()

    async def list_knowledge_sources(self) -> list[dict[str, str]]:
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT source_id, title, content FROM knowledge_sources ORDER BY source_id"
            )
            return [dict(row) for row in await cursor.fetchall()]

    async def save_style_examples(
        self,
        examples: Sequence[tuple[str, str]],
        *,
        overwrite: bool = True,
    ) -> None:
        if not examples:
            return
        conflict = (
            "DO UPDATE SET document=excluded.document"
            if overwrite
            else "DO NOTHING"
        )
        async with self._connect() as db:
            for example_id, document in examples:
                await db.execute(
                    f"""
                    INSERT INTO chat_style_examples(id, document, created_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(id) {conflict}
                    """,
                    (example_id, document, utc_now().isoformat()),
                )
            await db.commit()

    async def list_style_examples(self) -> list[dict[str, str]]:
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT id, document FROM chat_style_examples ORDER BY created_at, id"
            )
            return [dict(row) for row in await cursor.fetchall()]

    async def get_rag_store_metadata(self, key: str) -> str | None:
        async with self._connect() as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT value FROM rag_store_metadata WHERE key=?",
                (key,),
            )
            row = await cursor.fetchone()
            return str(row["value"]) if row is not None else None

    async def set_rag_store_metadata(self, key: str, value: str) -> None:
        async with self._connect() as db:
            await db.execute(
                """
                INSERT INTO rag_store_metadata(key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (key, value),
            )
            await db.commit()

