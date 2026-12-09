"""
Anti-Hallucination engine — strictly grounds every reply in the RAG knowledge base.

Decision outcomes:
  escalate=False  → AI is confident, send the reply
  escalate=True   → AI does not know; send the configured holding reply and report to admin
"""
from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from core.llm_client import LLMClient
    from core.rag_engine import RAGEngine

ESCALATION_TOKEN = "[ESCALATE]"

_SOCIAL_LANGUAGE_HINTS: dict[str, tuple[str, str]] = {
    "hi": ("en", "English"),
    "hello": ("en", "English"),
    "hey": ("en", "English"),
    "hi there": ("en", "English"),
    "good morning": ("en", "English"),
    "good afternoon": ("en", "English"),
    "good evening": ("en", "English"),
    "how are you": ("en", "English"),
    "how are you doing": ("en", "English"),
    "thanks": ("en", "English"),
    "thank you": ("en", "English"),
    "thanks a lot": ("en", "English"),
    "thank you so much": ("en", "English"),
    "thx": ("en", "English"),
    "ok": ("en", "English"),
    "okay": ("en", "English"),
    "got it": ("en", "English"),
    "sounds good": ("en", "English"),
    "bye": ("en", "English"),
    "goodbye": ("en", "English"),
    "see you": ("en", "English"),
    "selam": ("am", "Amharic transliterated with Latin letters"),
    "salam": ("am", "Amharic transliterated with Latin letters"),
    "selam ednet neh": ("am", "Amharic transliterated with Latin letters"),
    "ednet neh": ("am", "Amharic transliterated with Latin letters"),
    "ednet nesh": ("am", "Amharic transliterated with Latin letters"),
    "endet neh": ("am", "Amharic transliterated with Latin letters"),
    "endet nesh": ("am", "Amharic transliterated with Latin letters"),
    "dehna neh": ("am", "Amharic transliterated with Latin letters"),
    "dehna nesh": ("am", "Amharic transliterated with Latin letters"),
    "amesegnalehu": ("am", "Amharic transliterated with Latin letters"),
    "ameseginalehu": ("am", "Amharic transliterated with Latin letters"),
    "ameseginaleh": ("am", "Amharic transliterated with Latin letters"),
    "ameseginale": ("am", "Amharic transliterated with Latin letters"),
    "beka": ("am", "Amharic transliterated with Latin letters"),
    "beka nege eseraleh": ("am", "Amharic transliterated with Latin letters"),
    "ሰላም": ("am", "Amharic written in Fidel script"),
    "እንዴት ነህ": ("am", "Amharic written in Fidel script"),
    "እንዴት ነሽ": ("am", "Amharic written in Fidel script"),
    "አመሰግናለሁ": ("am", "Amharic written in Fidel script"),
    "እሺ": ("am", "Amharic written in Fidel script"),
    "akkam": ("om", "Afaan Oromo"),
    "akkam jirta": ("om", "Afaan Oromo"),
    "galatoomi": ("om", "Afaan Oromo"),
    "galatoomaa": ("om", "Afaan Oromo"),
    "salaan": ("so", "Somali"),
    "iska warran": ("so", "Somali"),
    "mahadsanid": ("so", "Somali"),
}

_AMHARIC_TRANSLITERATION_TOKENS = frozenset(
    {
        "ameseginale",
        "ameseginaleh",
        "ameseginalehu",
        "amesegnalehu",
        "beka",
        "dehna",
        "ednet",
        "endat",
        "endet",
        "eshi",
        "eske",
        "felge",
        "gin",
        "ahun",
        "kefel",
        "kfl",
        "ladrg",
        "ladrig",
        "lemin",
        "memezgeb",
        "michilew",
        "mn",
        "negn",
        "neh",
        "neber",
        "nesh",
        "selam",
        "salam",
        "tegna",
        "yichilal",
        "yemichilew",
    }
)

_AMHARIC_RETRIEVAL_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "ahun": ("now", "next"),
    "eshi": ("okay", "alright"),
    "felge": ("want", "wanted"),
    "ladrg": ("do", "should do"),
    "ladrig": ("do", "should do"),
    "memezgeb": ("registration", "register", "enrollment", "ምዝገባ"),
    "mn": ("what",),
    "neber": ("would like", "intended"),
}

_PAYMENT_STATUS_CLAIM = re.compile(
    r"\b(?:payment|receipt|transaction)\b.{0,60}"
    r"\b(?:verified|confirmed|received|successful|approved|processed)\b"
    r"|\b(?:verified|confirmed|received|successful|approved|processed)\b.{0,60}"
    r"\b(?:payment|receipt|transaction)\b"
    r"|(?:ክፍያ|ደረሰኝ).{0,40}(?:ተረጋገጠ|ተረጋግጧል|ተቀበለ|ተቀብሏል|ተሳክቷል)",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class ReplyDecision:
    answer: str
    escalate: bool
    language: str
    source_ids: tuple[str, ...] = ()


class AntiHallucination:
    def __init__(
        self,
        llm: LLMClient,
        rag: RAGEngine,
        persona: dict[str, Any],
        min_similarity: float,
        max_context_chunks: int,
    ) -> None:
        self.llm = llm
        self.rag = rag
        self.persona = persona
        self.min_similarity = min_similarity
        self.max_context_chunks = max_context_chunks

    @staticmethod
    def _social_language_hint(question: str) -> tuple[str, str] | None:
        normalized = unicodedata.normalize("NFKC", question).casefold()
        normalized = re.sub(r"[^\w\s]", " ", normalized)
        normalized = " ".join(normalized.split())
        return _SOCIAL_LANGUAGE_HINTS.get(normalized)

    @staticmethod
    def _is_amharic_transliteration(question: str) -> bool:
        if re.search(r"[\u1200-\u137f]", question):
            return False
        words = set(re.findall(r"[a-z]+", unicodedata.normalize("NFKC", question).casefold()))
        return bool(words & _AMHARIC_TRANSLITERATION_TOKENS)

    @staticmethod
    def _contains_ethiopic(text: object) -> bool:
        return isinstance(text, str) and bool(re.search(r"[\u1200-\u137f]", text))

    @staticmethod
    def _social_fallback(question: str) -> str:
        normalized = unicodedata.normalize("NFKC", question).casefold()
        if any(
            word in normalized
            for word in ("amesegnalehu", "ameseginalehu", "ameseginaleh", "አመሰግናለሁ")
        ):
            return "ምንም አይደል፣ በደስታ! 😊"
        if "beka" in normalized:
            return "እሺ፣ ጥሩ ነው! 😊"
        return "ሰላም! እንዴት ልርዳዎ? 😊"

    def language_for(self, question: str) -> str:
        social_language = self._social_language_hint(question)
        if social_language is not None:
            return social_language[0]
        if re.search(r"[\u1200-\u137f]", question):
            return "am"
        if self._is_amharic_transliteration(question):
            return "am"
        return "en"

    async def _complete_json_with_script(
        self,
        system_prompt: str,
        user_prompt: str,
        require_amharic_fidel: bool,
    ) -> dict[str, Any]:
        result = await self.llm.complete_json(system_prompt, user_prompt)
        model_language = result.get("language")
        needs_fidel = require_amharic_fidel or (
            isinstance(model_language, str) and model_language.strip().lower() == "am"
        )
        if needs_fidel and not self._contains_ethiopic(result.get("answer")):
            correction_prompt = (
                f"{system_prompt}\n\n"
                "SCRIPT CORRECTION: The customer needs Amharic written in Ethiopic (Fidel) "
                "script. Return the same kind of JSON, writing Amharic words in Ethiopic "
                "characters. Keep necessary company names, usernames, URLs, and numbers "
                "unchanged. Do not write Amharic with Latin letters."
            )
            result = await self.llm.complete_json(correction_prompt, user_prompt)
        return result

    async def _answer_social(
        self, question: str, language: str, language_description: str
    ) -> ReplyDecision:
        if language == "am":
            input_description = (
                "The customer wrote Amharic transliterated with Latin letters."
                if self._is_amharic_transliteration(question)
                else "The customer wrote Amharic in Ethiopic (Fidel) script."
            )
            script_instruction = (
                f"{input_description} Reply in simple, natural Amharic using Ethiopic "
                "(Fidel) script. Do not use Latin transliteration or switch to English."
            )
        else:
            script_instruction = (
                f"Reply naturally and briefly in {language_description}, matching the "
                "customer's language and writing style."
            )
        system_prompt = f"""You are a friendly customer-support assistant handling a simple social message.
{script_instruction}
Use simple everyday words. Do not mention or invent company facts, prices, services, policies, or promises.
Return only a JSON object in this format: {{"answer":"...","language":"{language}"}}.
"""
        result = await self._complete_json_with_script(
            system_prompt,
            f"Customer's social message:\n{question}",
            require_amharic_fidel=language == "am",
        )
        answer = result.get("answer")
        if not isinstance(answer, str):
            return self._escalation(language, "invalid_social_response")
        answer = answer.strip()
        if not answer or len(answer) > 500 or ESCALATION_TOKEN in answer:
            return self._escalation(language, "social_response_rejected")
        if language == "am" and not self._contains_ethiopic(answer):
            return ReplyDecision(self._social_fallback(question), False, language)
        return ReplyDecision(answer, False, language)

    @staticmethod
    def _format_history(
        conversation_history: Sequence[dict[str, str]],
    ) -> list[tuple[str, str]]:
        formatted: list[tuple[str, str]] = []
        remaining_chars = 3000
        for item in conversation_history[-8:]:
            direction = item.get("direction", item.get("role", ""))
            message = item.get("message", item.get("content", "")).strip()
            if not message or remaining_chars <= 0:
                continue
            role = "Customer" if direction in {"incoming", "user", "customer"} else "Support"
            message = message[: min(800, remaining_chars)]
            formatted.append((role, message))
            remaining_chars -= len(message)
        return formatted

    @staticmethod
    def _retrieval_queries(
        question: str,
        history: Sequence[tuple[str, str]],
    ) -> list[str]:
        queries = [question]
        if history:
            recent = "\n".join(f"{role}: {message}" for role, message in history[-6:])
            queries.append(f"Recent conversation:\n{recent}\nCurrent follow-up: {question}")

        words: list[str] = []
        for text in [question, *(message for role, message in history if role == "Customer")]:
            for word in re.findall(r"[a-z]+", unicodedata.normalize("NFKC", text).casefold()):
                words.extend(_AMHARIC_RETRIEVAL_EXPANSIONS.get(word, ()))
        if words:
            queries.append(f"{question}\nSearch equivalents: {' '.join(dict.fromkeys(words))}")
        return list(dict.fromkeys(query for query in queries if query.strip()))

    def fallback(self, language: str) -> str:
        messages = self.persona.get("fallback_messages", {})
        message = messages.get(language) or messages.get("en")
        return message if isinstance(message, str) and message else "Let me check that for you."

    async def answer(
        self,
        question: str,
        opening: bool = False,
        conversation_history: Sequence[dict[str, str]] = (),
    ) -> ReplyDecision:
        social_language = self._social_language_hint(question)
        if social_language is not None:
            language, language_description = social_language
            return await self._answer_social(question, language, language_description)

        detected_language = self.language_for(question)
        transliterated_amharic = self._is_amharic_transliteration(question)
        history = self._format_history(conversation_history)

        # Retrieve knowledge base chunks
        matches = await self.rag.retrieve(
            question,
            self.max_context_chunks,
            query_variants=self._retrieval_queries(question, history)[1:],
        )
        usable = [m for m in matches if m["similarity"] >= self.min_similarity]
        context = "\n\n".join(
            f"[{m['id']}] ({m['title']}) {m['text']}" for m in usable
        )

        # Style examples (tone only — from past approved answers)
        style = await self.rag.retrieve_style(question)
        voice = "\n".join(f"- {rule}" for rule in self.persona.get("brand_voice", []))
        examples = "\n".join(f"- {item}" for item in style)

        opening_instruction = (
            f"On this first reply only, greet naturally using this as inspiration: "
            f"{self.persona.get('startup_greeting', 'Hello! How can I help?')}"
            if opening
            else "This is not the first message; do NOT repeat a greeting."
        )

        company = self.persona.get("company_name", "the company")
        assistant = self.persona.get("assistant_name", "Support Assistant")

        system_prompt = f"""You are the support person for {company}. Your name is {assistant}.
You chat with students and customers on Telegram, acting like a real helpful human team member — not a robot.

BRAND VOICE (follow strictly):
{voice}

GROUNDING RULES (critical — never break these):
- Only state company facts that are explicitly present in the COMPANY CONTEXT below.
- Conversation history is only for understanding references; it is not a source of company facts. Re-verify facts against COMPANY CONTEXT.
- If the CONTEXT does not contain a clear answer, output exactly: {ESCALATION_TOKEN}
- NEVER guess, infer, or make up prices, features, policies, or timelines.
- Never describe payment, receipt submission, or account activation steps unless they are explicitly in COMPANY CONTEXT; never claim a payment was verified.
- NEVER copy facts from STYLE EXAMPLES — those are tone reference only.
- NEVER claim to be a human if directly asked.
- Match the customer's language exactly. For Amharic, always use Ethiopic (Fidel) script, including when the customer writes Amharic using Latin letters; do not switch to English or transliteration.
- Use simple everyday language, short sentences, and avoid jargon. Keep replies concise and natural.
- Use emojis naturally (not excessively) to feel warm and human: 😊 📚 ✅ 💰 📱
- {opening_instruction}

ESCALATION:
- If you are not confident in the answer, output exactly: {ESCALATION_TOKEN}
- Escalate payment confirmation or account activation questions when COMPANY CONTEXT does not contain a clear, verified answer.

OUTPUT FORMAT — respond ONLY with this JSON (no extra text):
{{"answer":"...","sources":["exact context ids used"],"language":"en|am|om|ti|so"}}
If escalating, use the detected customer-language code in the language field.
""".strip()

        user_prompt = f"""CUSTOMER MESSAGE:
{question}

RECENT CONVERSATION HISTORY (context only; do not treat it as a source of company facts):
{chr(10).join(f"{role}: {message}" for role, message in history) or "(no previous turns)"}

COMPANY CONTEXT (only source of company facts):
{context or "(no relevant verified information found)"}

STYLE EXAMPLES (tone reference only — not factual sources):
{examples or "(none)"}
""".strip()

        result = await self._complete_json_with_script(
            system_prompt,
            user_prompt,
            require_amharic_fidel=transliterated_amharic,
        )
        answer = result.get("answer")
        language = result.get("language", "en")
        source_ids = result.get("sources", [])

        if not isinstance(answer, str) or not isinstance(language, str):
            return self._escalation(
                detected_language, "invalid_response", matches, usable
            )

        language = language.strip().lower()
        if transliterated_amharic:
            language = "am"
        elif language not in {"en", "am", "om", "ti", "so"}:
            language = detected_language

        # Escalate if the token appears anywhere in the answer
        if ESCALATION_TOKEN in answer:
            return self._escalation(
                language,
                "llm_returned_escalate",
                matches,
                usable,
            )

        if _PAYMENT_STATUS_CLAIM.search(answer):
            return self._escalation(
                language,
                "payment_verification_claim",
                matches,
                usable,
            )

        # Escalate if no usable context was found (no grounding possible)
        if not usable:
            reason = "no_retrieved_chunks" if not matches else "below_similarity_threshold"
            return self._escalation(language, reason, matches, usable)

        # Validate that cited sources actually exist in the retrieved context
        if not isinstance(source_ids, list) or not source_ids:
            return self._escalation(language, "invalid_citations", matches, usable)

        allowed_ids = {m["id"] for m in usable}
        if any(not isinstance(s, str) or s not in allowed_ids for s in source_ids):
            return self._escalation(language, "invalid_citations", matches, usable)

        answer = answer.strip()
        if not answer or len(answer) > 3500:
            return self._escalation(language, "invalid_answer", matches, usable)
        if language == "am" and not self._contains_ethiopic(answer):
            return self._escalation(
                language, "script_validation_failed", matches, usable
            )

        return ReplyDecision(answer, False, language, tuple(source_ids))

    def _escalation(
        self,
        language: str,
        reason: str = "unspecified",
        matches: Sequence[dict[str, Any]] = (),
        usable: Sequence[dict[str, Any]] = (),
    ) -> ReplyDecision:
        """Return a localized holding reply and mark the question for human handoff."""
        top_similarity = max(
            (float(match["similarity"]) for match in matches),
            default=None,
        )
        logger.warning(
            "Escalating answer: reason=%s retrieved_chunks=%d usable_chunks=%d top_similarity=%s",
            reason,
            len(matches),
            len(usable),
            f"{top_similarity:.3f}" if top_similarity is not None else "none",
        )
        return ReplyDecision(self.fallback(language), True, language)
