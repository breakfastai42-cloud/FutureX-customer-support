import unittest

from core.anti_hallucination import AntiHallucination


class FakeRAG:
    def __init__(self, matches: list[dict[str, object]]) -> None:
        self.matches = matches

    async def retrieve(self, question: str, limit: int) -> list[dict[str, object]]:
        return self.matches

    async def retrieve_style(self, question: str) -> list[str]:
        return []


class FakeLLM:
    def __init__(self, result: dict[str, object]) -> None:
        self.result = result

    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        return self.result


class AntiHallucinationTests(unittest.IsolatedAsyncioTestCase):
    async def test_accepts_answer_with_retrieved_citation(self) -> None:
        rag = FakeRAG(
            [{"id": "faq:0", "title": "Returns", "text": "Returns are accepted within 14 days.", "similarity": 0.8}]
        )
        llm = FakeLLM({"answer": "Returns are accepted within 14 days.", "sources": ["faq:0"], "language": "en"})
        responder = AntiHallucination(llm, rag, {"fallback_messages": {"en": "Checking."}}, 0.35, 5)

        decision = await responder.answer("What is your return window?")

        self.assertFalse(decision.escalate)
        self.assertEqual(decision.source_ids, ("faq:0",))

    async def test_escalates_when_model_cites_unknown_source(self) -> None:
        rag = FakeRAG(
            [{"id": "faq:0", "title": "Returns", "text": "Returns accepted.", "similarity": 0.8}]
        )
        llm = FakeLLM({"answer": "A made-up answer.", "sources": ["not-retrieved"], "language": "en"})
        responder = AntiHallucination(llm, rag, {"fallback_messages": {"en": "Checking."}}, 0.35, 5)

        decision = await responder.answer("What is your policy?")

        self.assertTrue(decision.escalate)
        self.assertEqual(decision.answer, "Checking.")

    async def test_escalates_when_retrieval_is_below_threshold(self) -> None:
        rag = FakeRAG(
            [{"id": "faq:0", "title": "Returns", "text": "Unrelated content.", "similarity": 0.1}]
        )
        llm = FakeLLM({"answer": "Some answer.", "sources": ["faq:0"], "language": "en"})
        responder = AntiHallucination(llm, rag, {"fallback_messages": {"en": "Checking."}}, 0.35, 5)

        decision = await responder.answer("What are your hours?")

        self.assertTrue(decision.escalate)

    async def test_escalation_returns_configured_language_fallback(self) -> None:
        rag = FakeRAG(
            [{"id": "faq:0", "title": "Returns", "text": "Returns accepted.", "similarity": 0.1}]
        )
        llm = FakeLLM({"answer": "Ignored.", "sources": [], "language": "am"})
        responder = AntiHallucination(
            llm, rag, {"fallback_messages": {"am": "ይቅርታ፣ እያጣራን ነው።"}}, 0.35, 5
        )

        decision = await responder.answer("ጥያቄ")

        self.assertTrue(decision.escalate)
        self.assertEqual(decision.answer, "ይቅርታ፣ እያጣራን ነው።")
        self.assertEqual(decision.language, "am")


if __name__ == "__main__":
    unittest.main()
