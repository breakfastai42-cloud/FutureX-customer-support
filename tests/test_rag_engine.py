from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.rag_engine import RAGEngine


class FakeLLM:
    async def embed(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        return [[float(len(text)), float(sum(map(ord, text)) % 997), 1.0] for text in texts]


class RAGEngineTests(unittest.IsolatedAsyncioTestCase):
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
