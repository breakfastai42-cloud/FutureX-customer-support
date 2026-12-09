import unittest

from core.anti_hallucination import AntiHallucination, classify_topic_category


class FakeRAG:
    def __init__(self, matches: list[dict[str, object]]) -> None:
        self.matches = matches
        self.retrieve_calls = 0
        self.retrieval_queries: list[str] = []

    async def retrieve(
        self,
        question: str,
        limit: int,
        query_variants: list[str] | None = None,
    ) -> list[dict[str, object]]:
        self.retrieve_calls += 1
        self.retrieval_queries = [question, *(query_variants or [])]
        return self.matches

    async def retrieve_style(self, question: str) -> list[str]:
        return []


class FakeLLM:
    def __init__(self, result: dict[str, object]) -> None:
        self.result = result
        self.calls = 0
        self.prompts: list[str] = []
        self.user_prompts: list[str] = []

    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        self.calls += 1
        self.prompts.append(system_prompt)
        self.user_prompts.append(user_prompt)
        return self.result


class SequenceLLM:
    def __init__(self, results: list[dict[str, object]]) -> None:
        self.results = results
        self.calls = 0
        self.prompts: list[str] = []
        self.user_prompts: list[str] = []

    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        self.calls += 1
        self.prompts.append(system_prompt)
        self.user_prompts.append(user_prompt)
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

    async def test_prompt_lists_allowed_ids_and_retries_missing_citation_once(self) -> None:
        rag = FakeRAG(
            [{
                "id": "registration:0",
                "title": "Registration",
                "text": "Send the receipt to support.",
                "similarity": 0.8,
            }]
        )
        llm = SequenceLLM(
            [
                {
                    "action": "answer",
                    "answer": "Send the receipt to support.",
                    "sources": [],
                    "language": "en",
                },
                {
                    "action": "answer",
                    "answer": "Send the receipt to support.",
                    "sources": ["registration:0"],
                    "language": "en",
                },
            ]
        )
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        decision = await responder.answer("How do I register?")

        self.assertFalse(decision.escalate)
        self.assertEqual(decision.source_ids, ("registration:0",))
        self.assertEqual(llm.calls, 2)
        self.assertIn("ALLOWED_SOURCE_IDS", llm.user_prompts[0])
        self.assertIn("- registration:0", llm.user_prompts[0])
        self.assertIn("CITATION CORRECTION", llm.prompts[1])
        self.assertIn('action="answer"', llm.prompts[1])

    async def test_unambiguous_bracket_and_file_suffix_variants_normalize(self) -> None:
        rag = FakeRAG(
            [{
                "id": "registration.md:0",
                "title": "Registration",
                "text": "Send the receipt to support.",
                "similarity": 0.8,
            }]
        )
        llm = FakeLLM({
            "action": "answer",
            "answer": "Send the receipt to support.",
            "sources": [" [ registration.txt:0 ] "],
            "language": "en",
        })
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        decision = await responder.answer("How do I register?")

        self.assertFalse(decision.escalate)
        self.assertEqual(decision.source_ids, ("registration.md:0",))
        self.assertEqual(llm.calls, 1)

    async def test_ambiguous_citation_alias_is_rejected(self) -> None:
        responder = AntiHallucination(FakeLLM({}), FakeRAG([]), {}, 0.35, 5)

        ambiguous_variants = (
            (
                "registration.md:0",
                ["registration:0", "registration.txt:0"],
            ),
            (
                "faq   entry:0",
                ["faq entry:0", "faq  entry:0"],
            ),
        )
        for citation, allowed_ids in ambiguous_variants:
            with self.subTest(citation=citation):
                normalized, invalid = responder._normalize_source_ids(
                    [citation],
                    allowed_ids,
                )

                self.assertEqual(normalized, ())
                self.assertEqual(invalid, [citation])

    async def test_invalid_citation_retry_stays_strict_and_redacts_log_values(self) -> None:
        rag = FakeRAG(
            [{
                "id": "faq:0",
                "title": "Returns",
                "text": "Returns are accepted.",
                "similarity": 0.8,
            }]
        )
        private_value = "customer@example.com 0911234567"
        llm = SequenceLLM(
            [
                {
                    "action": "answer",
                    "answer": "Returns are accepted.",
                    "sources": [private_value],
                    "language": "en",
                },
                {
                    "action": "answer",
                    "answer": "Returns are accepted.",
                    "sources": [private_value],
                    "language": "en",
                },
            ]
        )
        responder = AntiHallucination(
            llm,
            rag,
            {"fallback_messages": {"en": "Checking."}},
            0.35,
            5,
        )

        with self.assertLogs("core.anti_hallucination", level="WARNING") as captured:
            decision = await responder.answer("What is your return policy?")

        self.assertTrue(decision.escalate)
        self.assertEqual(decision.reason, "invalid_citations")
        self.assertEqual(llm.calls, 2)
        log_output = "\n".join(captured.output)
        self.assertIn("invalid_sources=", log_output)
        self.assertIn("allowed_source_ids=['faq:0']", log_output)
        self.assertIn("[redacted-email]", log_output)
        self.assertIn("[redacted-phone]", log_output)
        self.assertNotIn(private_value, log_output)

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

        with self.assertLogs("core.anti_hallucination", level="WARNING") as captured:
            decision = await responder.answer("What are your hours?")

        self.assertTrue(decision.escalate)
        log_output = "\n".join(captured.output)
        self.assertIn("reason=below_similarity_threshold", log_output)
        self.assertIn("retrieved_chunks=1", log_output)
        self.assertIn("usable_chunks=0", log_output)
        self.assertIn("top_similarity=0.100", log_output)

    async def test_vague_question_without_chunks_returns_deterministic_clarification(self) -> None:
        rag = FakeRAG([])
        llm = FakeLLM({})
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        decision = await responder.answer("How much?")

        self.assertEqual(decision.outcome, "clarify")
        self.assertFalse(decision.escalate)
        self.assertIn("clarify", decision.answer.lower())
        self.assertEqual(decision.source_ids, ())
        self.assertEqual(llm.calls, 0)
        self.assertEqual(rag.retrieve_calls, 0)

    async def test_vague_question_after_only_a_greeting_still_clarifies(self) -> None:
        rag = FakeRAG([])
        llm = FakeLLM({})
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        decision = await responder.answer(
            "How much?",
            conversation_history=[
                {"direction": "incoming", "message": "Hello"},
                {"direction": "outgoing", "message": "Hello! How can I help?"},
            ],
        )

        self.assertEqual(decision.outcome, "clarify")
        self.assertFalse(decision.escalate)
        self.assertEqual(llm.calls, 0)
        self.assertEqual(rag.retrieve_calls, 0)

    async def test_vague_question_after_amharic_greeting_keeps_amharic_script(self) -> None:
        responder = AntiHallucination(
            FakeLLM({}),
            FakeRAG([]),
            {},
            0.35,
            5,
        )
        decision = await responder.answer(
            "How much?",
            conversation_history=[
                {"direction": "outgoing", "message": "ሰላም! እንዴት ልርዳዎ?"},
            ],
        )
        self.assertEqual(decision.outcome, "clarify")
        self.assertEqual(decision.language, "am")
        self.assertRegex(decision.answer, r"[\u1200-\u137f]")

    async def test_keyboard_smash_always_gets_safe_clarification_without_model_call(self) -> None:
        rag = FakeRAG([])
        llm = FakeLLM({})
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        decision = await responder.answer("ashhjhasahjdaha")

        self.assertEqual(decision.outcome, "clarify")
        self.assertFalse(decision.escalate)
        self.assertEqual(decision.reason, "unintelligible_input")
        self.assertIn("clarify", decision.answer.lower())
        self.assertEqual(llm.calls, 0)
        self.assertEqual(rag.retrieve_calls, 0)

    async def test_symbols_and_single_word_without_context_are_clarified(self) -> None:
        for question in ("???", "registration"):
            with self.subTest(question=question):
                responder = AntiHallucination(
                    FakeLLM({}),
                    FakeRAG([]),
                    {},
                    0.35,
                    5,
                )
                decision = await responder.answer(question)
                self.assertEqual(decision.outcome, "clarify")
                self.assertFalse(decision.escalate)

    async def test_gibberish_clarification_uses_recent_amharic_language(self) -> None:
        responder = AntiHallucination(FakeLLM({}), FakeRAG([]), {}, 0.35, 5)
        decision = await responder.answer(
            "ashhjhasahjdaha",
            conversation_history=[
                {"direction": "incoming", "message": "Memezgeb felge neber"},
                {"direction": "outgoing", "message": "እሺ፣ እርዳዎታለሁ።"},
            ],
        )
        self.assertEqual(decision.outcome, "clarify")
        self.assertEqual(decision.language, "am")
        self.assertRegex(decision.answer, r"[\u1200-\u137f]")

    async def test_amharic_clarification_uses_ethiopic_script(self) -> None:
        rag = FakeRAG([])
        llm = FakeLLM(
            {
                "outcome": "clarify",
                "answer": "የትኛውን ኮርስ ማለትዎ ነው?",
                "sources": [],
                "language": "am",
            }
        )
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        decision = await responder.answer("Eshi mn ladrg ahun")

        self.assertEqual(decision.outcome, "clarify")
        self.assertEqual(decision.language, "am")
        self.assertRegex(decision.answer, r"[\u1200-\u137f]")

    async def test_clear_unsupported_question_escalates_without_answering(self) -> None:
        rag = FakeRAG([])
        llm = FakeLLM(
            {
                "outcome": "escalate",
                "answer": "[ESCALATE]",
                "sources": [],
                "language": "en",
            }
        )
        responder = AntiHallucination(
            llm,
            rag,
            {"fallback_messages": {"en": "Our team will check."}},
            0.35,
            5,
        )

        decision = await responder.answer("Can you arrange a scholarship for me?")

        self.assertEqual(decision.outcome, "escalate")
        self.assertTrue(decision.escalate)
        self.assertEqual(decision.answer, "Our team will check.")
        self.assertEqual(decision.reason, "llm_returned_escalate")

    async def test_payment_verification_cannot_be_routed_to_clarification(self) -> None:
        rag = FakeRAG([])
        llm = FakeLLM(
            {
                "outcome": "clarify",
                "answer": "Which transaction are you asking about?",
                "sources": [],
                "language": "en",
            }
        )
        responder = AntiHallucination(
            llm,
            rag,
            {"fallback_messages": {"en": "Our team will check."}},
            0.35,
            5,
        )

        decision = await responder.answer("Can you verify my payment receipt?")

        self.assertEqual(decision.outcome, "escalate")
        self.assertEqual(decision.reason, "human_verification_required")

    async def test_clarify_cannot_bypass_answer_citation_or_fact_guards(self) -> None:
        unsafe_clarifications = (
            {
                "outcome": "clarify",
                "answer": "The package costs 500 birr. Which one do you mean?",
                "sources": [],
                "language": "en",
            },
            {
                "outcome": "clarify",
                "answer": "Which course do you mean?",
                "sources": ["unverified:0"],
                "language": "en",
            },
            {
                "outcome": "clarify",
                "answer": "Which package, our prices vary?",
                "sources": [],
                "language": "en",
            },
        )
        for result in unsafe_clarifications:
            with self.subTest(result=result):
                rag = FakeRAG(
                    [{
                        "id": "course:0",
                        "title": "Courses",
                        "text": "Verified course catalog.",
                        "similarity": 0.8,
                    }]
                )
                responder = AntiHallucination(
                    FakeLLM(result),
                    rag,
                    {"fallback_messages": {"en": "Checking with the team."}},
                    0.35,
                    5,
                )

                decision = await responder.answer(
                    "How much?",
                    conversation_history=[
                        {"direction": "incoming", "message": "I am asking about a course."}
                    ],
                )

                self.assertEqual(decision.outcome, "clarify")
                self.assertFalse(decision.escalate)
                self.assertEqual(decision.reason, "unsafe_clarification_replaced")
                self.assertNotIn("500 birr", decision.answer)

        no_context_responder = AntiHallucination(
            FakeLLM({
                "outcome": "answer",
                "answer": "The course costs 500 birr.",
                "sources": ["fake:0"],
                "language": "en",
            }),
            FakeRAG([]),
            {},
            0.35,
            5,
        )
        ungrounded = await no_context_responder.answer(
            "What are your current course requirements?"
        )
        self.assertEqual(ungrounded.outcome, "escalate")
        self.assertEqual(ungrounded.reason, "no_retrieved_chunks")

    async def test_logs_escalation_when_model_requests_handoff_without_customer_text(self) -> None:
        rag = FakeRAG(
            [{"id": "faq:0", "title": "Registration", "text": "Verified steps.", "similarity": 0.8}]
        )
        llm = FakeLLM({"answer": "[ESCALATE]", "sources": [], "language": "en"})
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        with self.assertLogs("core.anti_hallucination", level="WARNING") as captured:
            decision = await responder.answer("Contains customer PII that must not be logged")

        self.assertTrue(decision.escalate)
        log_output = "\n".join(captured.output)
        self.assertIn("reason=llm_returned_escalate", log_output)
        self.assertIn("top_similarity=0.800", log_output)
        self.assertNotIn("customer PII", log_output)

    async def test_escalation_returns_configured_language_fallback(self) -> None:
        rag = FakeRAG(
            [{"id": "faq:0", "title": "Returns", "text": "Returns accepted.", "similarity": 0.1}]
        )
        llm = FakeLLM({"answer": "Ignored.", "sources": [], "language": "am"})
        responder = AntiHallucination(
            llm, rag, {"fallback_messages": {"am": "ይቅርታ፣ እያጣራን ነው።"}}, 0.35, 5
        )

        decision = await responder.answer("የመመለሻ ፖሊሲያችሁ ምንድነው?")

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

    async def test_transliterated_registration_followup_uses_recent_grounded_context(self) -> None:
        rag = FakeRAG(
            [{
                "id": "registration:0",
                "title": "Registration and payment",
                "text": "For registration, send the payment receipt and chosen package to support.",
                "similarity": 0.8,
            }]
        )
        llm = FakeLLM({
            "answer": "የክፍያ ደረሰኙንና የመረጡትን ፓኬጅ ለድጋፍ ይላኩ።",
            "sources": ["registration:0"],
            "language": "am",
        })
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)
        history = [
            {"direction": "incoming", "message": "Memezgeb felge neber"},
            {
                "direction": "outgoing",
                "message": "For registration, send the payment receipt and package to support.",
            },
        ]

        decision = await responder.answer(
            "Eshi mn ladrg ahun",
            conversation_history=history,
        )

        self.assertFalse(decision.escalate)
        self.assertEqual(decision.language, "am")
        self.assertEqual(
            decision.answer,
            "የክፍያ ደረሰኙንና የመረጡትን ፓኬጅ ለድጋፍ ይላኩ።",
        )
        self.assertEqual(decision.source_ids, ("registration:0",))
        self.assertTrue(any("registration" in query for query in rag.retrieval_queries))
        self.assertIn("Memezgeb felge neber", llm.user_prompts[0])
        self.assertIn("context only; do not treat it as a source", llm.user_prompts[0])

    async def test_unsupported_contextual_followup_still_escalates(self) -> None:
        rag = FakeRAG([])
        llm = FakeLLM({"answer": "[ESCALATE]", "sources": [], "language": "am"})
        responder = AntiHallucination(
            llm,
            rag,
            {"fallback_messages": {"am": "እያጣራን ነው።"}},
            0.35,
            5,
        )

        decision = await responder.answer(
            "Eshi mn ladrg ahun",
            conversation_history=[
                {"direction": "incoming", "message": "Memezgeb felge neber"},
                {"direction": "outgoing", "message": "I can help with registration."},
            ],
        )

        self.assertTrue(decision.escalate)
        self.assertEqual(decision.answer, "እያጣራን ነው።")

    async def test_payment_verification_claim_is_never_sent(self) -> None:
        for answer, language in (
            ("Your payment has been verified.", "en"),
            ("ክፍያዎ ተረጋግጧል።", "am"),
        ):
            with self.subTest(language=language):
                fallback = (
                    "I will check with the team."
                    if language == "en"
                    else "እያጣራን ነው።"
                )
                rag = FakeRAG(
                    [{
                        "id": "registration:0",
                        "title": "Registration",
                        "text": "Send the payment receipt to support.",
                        "similarity": 0.8,
                    }]
                )
                llm = FakeLLM({
                    "answer": answer,
                    "sources": ["registration:0"],
                    "language": language,
                })
                responder = AntiHallucination(
                    llm,
                    rag,
                    {"fallback_messages": {language: fallback}},
                    0.35,
                    5,
                )

                decision = await responder.answer("Has my payment gone through?")

                self.assertTrue(decision.escalate)
                self.assertEqual(decision.answer, fallback)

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

    async def test_gibberish_variants_clarify_without_escalating(self) -> None:
        rag = FakeRAG([])
        llm = FakeLLM({"action": "answer", "answer": "Should not be called", "sources": []})
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)

        for gibberish in ("ashhjhasahjdaha", "klsdjf", "ashhjhasahjdaha fghjkl", "zzzzzz", "???"):
            with self.subTest(gibberish=gibberish):
                decision = await responder.answer(gibberish)
                self.assertFalse(decision.escalate)
                self.assertEqual(decision.outcome, "clarify")
                self.assertEqual(llm.calls, 0)

        self.assertFalse(responder._looks_like_gibberish("registration"))
        self.assertFalse(responder._looks_like_gibberish("strength"))
        self.assertFalse(responder._looks_like_gibberish("eshi mn ladrg ahun"))

    async def test_follow_up_uses_user_history_for_retrieval_and_prompt(self) -> None:
        rag = FakeRAG(
            [{"id": "pricing:0", "title": "Pricing", "text": "Grade 11 costs 1500 ETB.", "similarity": 0.9}]
        )
        llm = FakeLLM({
            "action": "answer",
            "answer": "Grade 11 costs 1500 ETB.",
            "sources": ["pricing:0"],
            "language": "en",
            "topic_category": "Pricing",
        })
        responder = AntiHallucination(llm, rag, {}, 0.35, 5)
        history = [
            {"direction": "incoming", "message": "I want Grade 11 courses"},
            {"direction": "outgoing", "message": "We offer Grade 11 subjects."},
        ]

        decision = await responder.answer("how much is it?", conversation_history=history)

        self.assertFalse(decision.escalate)
        self.assertEqual(decision.topic_category, "Pricing")
        self.assertTrue(any("I want Grade 11 courses how much is it?" in q for q in rag.retrieval_queries))
        self.assertIn("THIS USER'S CONVERSATION HISTORY", llm.user_prompts[0])
        self.assertIn("I want Grade 11 courses", llm.user_prompts[0])

    async def test_classifies_questions_without_uncategorized(self) -> None:
        self.assertEqual(classify_topic_category("How much is Grade 11?"), "Pricing")
        self.assertEqual(classify_topic_category("How do I register?"), "Registration")
        self.assertEqual(classify_topic_category("Video won't load, error"), "Technical support")
        self.assertEqual(classify_topic_category("Do you have Grade 10 biology?"), "Courses")
        self.assertEqual(classify_topic_category("I paid with Telebirr"), "Payments")
        self.assertEqual(classify_topic_category("Hello"), "General")


if __name__ == "__main__":
    unittest.main()
