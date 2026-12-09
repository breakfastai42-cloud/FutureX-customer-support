from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.rag_engine import RAGEngine
from database.db import Database


class FakeLLM:
    async def embed(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        return [[float(len(text)), float(sum(map(ord, text)) % 997), 1.0] for text in texts]


class RAGEngineTests(unittest.IsolatedAsyncioTestCase):
    async def test_persistent_store_migrates_local_chroma_and_restores_after_restart(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            database = Database(root / "state.sqlite3")
            await database.initialize()
            llm = FakeLLM()
            legacy_rag = None
            restarted_rag = None
            try:
                legacy_rag = RAGEngine(root / "legacy-chroma", llm)
                await legacy_rag.add_knowledge(
                    "Uploaded FAQ",
                    "The verified registration process starts in the student portal.",
                    source_id="uploaded-faq",
                )
                await legacy_rag.add_style_example(
                    "Can you help me register?",
                    "Of course, I can guide you through the verified steps.",
                )
                legacy_rag.database = database

                migrated = await legacy_rag.sync_persistent_data()
                self.assertEqual(migrated["migrated_local_data"], 2)

                restarted_rag = RAGEngine(
                    root / "fresh-chroma",
                    llm,
                    database=database,
                )
                restored = await restarted_rag.sync_persistent_data()

                self.assertEqual(restored["knowledge_sources"], 1)
                self.assertEqual(restored["style_examples"], 1)
                entries = await restarted_rag.list_knowledge()
                self.assertEqual(entries[0]["id"], "uploaded-faq")
                self.assertIn("student portal", entries[0]["content"])
                self.assertTrue(
                    await restarted_rag.retrieve_style("help me register")
                )

                await restarted_rag.delete_knowledge("uploaded-faq")
                self.assertEqual(await database.list_knowledge_sources(), [])
            finally:
                if restarted_rag is not None:
                    restarted_rag.client.close()
                if legacy_rag is not None:
                    legacy_rag.client.close()
                await database.close()

    async def test_sync_knowledge_directory_is_idempotent_and_updates_changed_files(self) -> None:
        rag = RAGEngine(None, FakeLLM())
        with TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            source = directory / "02_pricing_packages.txt"
            source.write_text("Verified package price is 100 birr.", encoding="utf-8")

            self.assertEqual(await rag.sync_knowledge_directory(directory), 1)
            self.assertEqual(await rag.sync_knowledge_directory(directory), 0)

            source.write_text("Verified updated package price is 120 birr.", encoding="utf-8")
            self.assertEqual(await rag.sync_knowledge_directory(directory), 1)

        entries = await rag.list_knowledge()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["id"], "starter:02_pricing_packages.txt")
        self.assertIn("120 birr", entries[0]["content"])

    async def test_knowledge_crud_and_style_collection(self) -> None:
        rag = RAGEngine(None, FakeLLM(), chunk_size=32, overlap=4)
        source_id = await rag.add_knowledge(
            "Returns",
            "Customers may return unused goods within fourteen days of purchase.",
        )
        self.assertTrue(await rag.list_knowledge())
        self.assertTrue(await rag.retrieve("return policy", 3))

        await rag.add_knowledge("Updated returns", "Returns accepted for seven days.", source_id)
        entries = await rag.list_knowledge()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["title"], "Updated returns")
        stored = rag.knowledge.get(where={"source_id": source_id}, include=["documents"])
        self.assertEqual(len(stored["ids"]), 1)
        self.assertTrue(
            await rag.retrieve(
                "return policy",
                3,
                query_variants=["customer asks about returning an item"],
            )
        )

        await rag.add_style_example("How can I return this?", "I’d be glad to help with that.")
        self.assertTrue(await rag.retrieve_style("return this"))

        await rag.delete_knowledge(source_id)
        self.assertEqual(await rag.list_knowledge(), [])


if __name__ == "__main__":
    unittest.main()
