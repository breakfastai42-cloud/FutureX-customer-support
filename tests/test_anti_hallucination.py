import unittest

from core.anti_hallucination import AntiHallucination


class FakeRAG:
    def __init__(self, matches: list[dict[str, object]]) -> None:
        self.matches = matches
        self.retrieve_calls = 0

    async def retrieve(self, question: str, limit: int) -> list[dict[str, object]]:
        self.retrieve_calls += 1
        return self.matches

    async def retrieve_style(self, question: str) -> list[str]:
        return []


class FakeLLM:
    def __init__(self, result: dict[str, object]) -> None:
        self.result = result
        self.calls = 0
        self.prompts: list[str] = []

    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        self.calls += 1
        self.prompts.append(system_prompt)
        return self.result


class SequenceLLM:
    def __init__(self, results: list[dict[str, object]]) -> None:
        self.results = results
        self.calls = 0
        self.prompts: list[str] = []

    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        self.calls += 1
        self.prompts.append(system_prompt)
        return self.results.pop(0)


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

    async def test_amharic_transliterated_small_talk_uses_llm_in_input_language(self) -> None:
        rag = FakeRAG([])
        expected_reply = "ደህና ነኝ፣ አመሰግናለሁ። እርስዎስ?"
        llm = FakeLLM({"answer": expected_reply, "sources": [], "language": "am"})
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        for question in ("selam", "ednet neh", "amesegnalehu", "beka nege eseraleh"):
            with self.subTest(question=question):
                decision = await responder.answer(question)
                self.assertFalse(decision.escalate)
                self.assertEqual(decision.language, "am")
                self.assertEqual(decision.answer, expected_reply)

        self.assertEqual(llm.calls, 4)
        self.assertEqual(rag.retrieve_calls, 0)
        self.assertTrue(
            all(
                "amharic transliterated with latin letters" in prompt.casefold()
                and "ethiopic (fidel) script" in prompt.casefold()
                and "do not use latin transliteration" in prompt.casefold()
                for prompt in llm.prompts
            )
        )

    async def test_transliterated_amharic_retries_when_model_uses_latin_script(self) -> None:
        rag = FakeRAG([])
        llm = SequenceLLM(
            [
                {"answer": "Dehna negn.", "language": "am"},
                {"answer": "ደህና ነኝ።", "language": "am"},
            ]
        )
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        decision = await responder.answer("endet neh")

        self.assertEqual(decision.answer, "ደህና ነኝ።")
        self.assertEqual(decision.language, "am")
        self.assertEqual(llm.calls, 2)
        self.assertIn("SCRIPT CORRECTION", llm.prompts[1])

    async def test_transliterated_social_reply_never_returns_latin_after_retry(self) -> None:
        rag = FakeRAG([])
        llm = FakeLLM({"answer": "You're welcome!", "language": "am"})
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        decision = await responder.answer("amesegnalehu")

        self.assertFalse(decision.escalate)
        self.assertEqual(decision.answer, "ምንም አይደል፣ በደስታ! 😊")
        self.assertEqual(llm.calls, 2)

    async def test_transliterated_company_question_is_amharic_fidel_and_grounded(self) -> None:
        rag = FakeRAG(
            [{"id": "registration:0", "title": "Registration", "text": "Register in the app.", "similarity": 0.8}]
        )
        llm = SequenceLLM(
            [
                {
                    "answer": "Register in the app.",
                    "sources": ["registration:0"],
                    "language": "en",
                },
                {
                    "answer": "በመተግበሪያው ይመዝገቡ።",
                    "sources": ["registration:0"],
                    "language": "am",
                },
            ]
        )
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        decision = await responder.answer(
            "selam endedt new le 12tegna kfl memezgeb yemichilew"
        )

        self.assertEqual(decision.language, "am")
        self.assertFalse(decision.escalate)
        self.assertEqual(decision.answer, "በመተግበሪያው ይመዝገቡ።")
        self.assertEqual(decision.source_ids, ("registration:0",))
        self.assertEqual(llm.calls, 2)
        self.assertIn("SCRIPT CORRECTION", llm.prompts[1])

    async def test_company_question_still_uses_grounded_path(self) -> None:
        rag = FakeRAG([])
        llm = FakeLLM({"answer": "[ESCALATE]", "sources": [], "language": "en"})
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        decision = await responder.answer("How much does the course cost?")

        self.assertTrue(decision.escalate)
        self.assertEqual(llm.calls, 1)

    async def test_language_for_social_fallback_uses_customer_language(self) -> None:
        responder = AntiHallucination(FakeLLM({}), FakeRAG([]), {}, 0.35, 5)

        self.assertEqual(responder.language_for("ednet neh"), "am")
        self.assertEqual(responder.language_for("ሰላም"), "am")
        self.assertEqual(
            responder.language_for("selam endedt new le 12tegna kfl memezgeb yemichilew"),
            "am",
        )
        self.assertEqual(responder.language_for("hello"), "en")


if __name__ == "__main__":
    unittest.main()
