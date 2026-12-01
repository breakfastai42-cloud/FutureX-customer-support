import unittest

from core.rag_engine import RAGEngine


class FakeLLM:
    async def embed(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        return [[float(len(text)), float(sum(map(ord, text)) % 997), 1.0] for text in texts]


class RAGEngineTests(unittest.IsolatedAsyncioTestCase):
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

        await rag.add_style_example("How can I return this?", "I’d be glad to help with that.")
        self.assertTrue(await rag.retrieve_style("return this"))

        await rag.delete_knowledge(source_id)
        self.assertEqual(await rag.list_knowledge(), [])


if __name__ == "__main__":
    unittest.main()
