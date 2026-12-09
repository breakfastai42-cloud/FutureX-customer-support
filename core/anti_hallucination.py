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
from typing import TYPE_CHECKING, Any, Literal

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
_CITATION_FILE_SUFFIX = re.compile(r"^(.+?)\.(?:txt|md)(:\d+)?$", re.IGNORECASE)
_CITATION_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_CITATION_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{6,}\d(?!\w)")

_HUMAN_VERIFICATION_REQUEST = re.compile(
    r"\b(?:verify|confirm|check|track|status|received|arrived|get|got|active|activated)\b.{0,80}"
    r"\b(?:payment|receipt|transaction|transfer|deposit|account|activation)\b"
    r"|\b(?:payment|receipt|transaction|transfer|deposit|account|activation)\b.{0,80}"
    r"\b(?:verify|confirm|check|track|status|received|arrived|get|got|activate|activated|active)\b"
    r"|(?:ክፍያ|ደረሰኝ|መለያ|ትራንስፈር).{0,50}(?:ተረጋገጠ|ተቀበለ|ደረሰ|አንቀሳቅስ|አረጋግጥ)",
    re.IGNORECASE | re.DOTALL,
)

_CLARIFICATION_STARTS: dict[str, re.Pattern[str]] = {
    "en": re.compile(
        r"^(?:what|which|who|whom|whose|where|when|why|how|can|could|would|do|does|did|is|are|please)\b",
        re.IGNORECASE,
    ),
    "am": re.compile(
        r"^(?:ምን|የትኛው\w*|የትኛዋ\w*|የት\w*|መቼ|ለምን|ማን|እንዴት|እባክዎ)",
    ),
    "om": re.compile(r"^(?:maal|kam|akkam|eessa|yoom|eenyu)\b", re.IGNORECASE),
    "so": re.compile(r"^(?:maxay|kee|sidee|xagee|goorma|yaa|ma)\b", re.IGNORECASE),
    "ti": re.compile(r"^(?:እንታይ|ኣየናይ\w*|ኣበይ|መዓስ|መን|ከመይ)"),
}
_VAGUE_MESSAGES = frozenset(
    {
        "how",
        "how much",
        "what should i do now",
        "what should i do next",
        "what do i do now",
        "what do i do next",
        "what now",
        "and now",
        "it doesnt work",
        "it does not work",
        "it is not working",
        "it isnt working",
        "not working",
        "help me",
        "please help",
        "please help me",
        "i need help",
        "can you help",
        "can you help me",
        "eshi mn ladrg ahun",
    }
)
_KEYBOARD_SMASHES = (
    "asdf", "sdfg", "dfgh", "fghj", "ghjk", "hjkl",
    "qwer", "wert", "erty", "rtyu", "tyui", "uiop",
    "qwerty", "zxcv", "xcvb", "cvbn", "vbnm",
)
_SHORT_VOWELLESS_ALLOWLIST = frozenset({"https", "http", "www", "html", "pdf", "sms", "thx", "pls", "plz"})

_UNSUPPORTED_CLARIFICATION_CLAIM = re.compile(
    r"\b(?:we|our|you|your|it|this|that)\s+"
    r"(?:are|is|was|were|costs?|includes?|offers?|provides?|requires?|will|has|have|"
    r"can|must|varies|vary|changes|change|depends)\b"
    r"|\b(?:free|discount|guaranteed|available now)\b"
    r"|(?:ተረጋገጠ|ተቀበለ|ተቀብሏል|ዋጋው ነው|ክፍያው ነው)",
    re.IGNORECASE,
)


CANONICAL_TOPIC_CATEGORIES: tuple[str, ...] = (
    "Registration",
    "Pricing",
    "Payments",
    "Account access",
    "Technical support",
    "Courses",
    "Exams",
    "App features",
    "General",
)
_CATEGORY_ALIASES: dict[str, str] = {
    "registration": "Registration",
    "register": "Registration",
    "enrollment": "Registration",
    "pricing": "Pricing",
    "price": "Pricing",
    "packages": "Pricing",
    "pricing & packages": "Pricing",
    "payments": "Payments",
    "payment": "Payments",
    "registration & payment": "Payments",
    "account access": "Account access",
    "account": "Account access",
    "login": "Account access",
    "technical support": "Technical support",
    "technical": "Technical support",
    "support": "Technical support",
    "courses": "Courses",
    "course": "Courses",
    "courses & app features": "Courses",
    "exams": "Exams",
    "exam": "Exams",
    "app features": "App features",
    "app": "App features",
    "general": "General",
    "greeting": "General",
    "general / greeting": "General",
}
_CATEGORY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Payments",
        re.compile(
            r"\b(?:pay|paid|payment|receipt|telebirr|cbe|chapa|bank|transfer|deposit|"
            r"transaction|invoice|locked|kefel|kfl)\b|ክፍያ|ደረሰኝ|ቴሌብር|ባንክ",
            re.IGNORECASE,
        ),
    ),
    (
        "Pricing",
        re.compile(
            r"\b(?:price|pricing|cost|costs|fee|fees|tuition|how much|discount|package|"
            r"packages|plan|birr|etb|snt|sint)\b|ዋጋ|ስንት",
            re.IGNORECASE,
        ),
    ),
    (
        "Registration",
        re.compile(
            r"\b(?:register|registration|sign\s*up|signup|enroll|enrollment|join|"
            r"create account|memezgeb)\b|ምዝገባ|መመዝገብ",
            re.IGNORECASE,
        ),
    ),
    (
        "Account access",
        re.compile(
            r"\b(?:login|log\s*in|sign\s*in|password|passcode|forgot|otp|username|"
            r"phone number|activate|activation|verify account)\b|ፓስወርድ|መግባት|መለያ",
            re.IGNORECASE,
        ),
    ),
    (
        "Technical support",
        re.compile(
            r"\b(?:error|bug|crash|not working|doesn'?t work|isn'?t working|won'?t load|"
            r"not loading|black screen|buffering|broken|issue|problem|install|update)\b"
            r"|ችግር|አይሰራም",
            re.IGNORECASE,
        ),
    ),
    (
        "Exams",
        re.compile(
            r"\b(?:exam|exams|test|tests|quiz|quizzes|mock|past paper|result|results|score)\b"
            r"|ፈተና|ውጤት",
            re.IGNORECASE,
        ),
    ),
    (
        "App features",
        re.compile(
            r"\b(?:offline|download|certificate|bookmark|dark mode|feature|features)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Courses",
        re.compile(
            r"\b(?:course|courses|lesson|lessons|subject|subjects|grade\s*\d+|"
            r"math|physics|chemistry|biology|english|curriculum)\b|ክፍል|ትምህርት|ኮርስ",
            re.IGNORECASE,
        ),
    ),
)


def classify_topic_category(
    question: str,
    history: Sequence[tuple[str, str]] = (),
    retrieved_titles: Sequence[str] = (),
    llm_category: object = None,
) -> str:
    if isinstance(llm_category, str):
        normalized = " ".join(llm_category.strip().casefold().split())
        if normalized in _CATEGORY_ALIASES:
            return _CATEGORY_ALIASES[normalized]

    combined = " ".join(
        [
            question,
            *retrieved_titles,
            *(message for role, message in history[-4:] if role == "Customer"),
        ]
    )
    for category, pattern in _CATEGORY_RULES:
        if pattern.search(combined):
            return category
    return "General"


@dataclass(frozen=True)
class ReplyDecision:
    answer: str
    escalate: bool
    language: str
    source_ids: tuple[str, ...] = ()
    outcome: Literal["answer", "clarify", "escalate"] = "answer"
    reason: str = ""
    topic_category: str = "General"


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

    @classmethod
    def _is_gibberish_word(cls, word: str) -> bool:
        if not word.isascii():
            return False
        if any(pattern in word for pattern in _KEYBOARD_SMASHES):
            return True
        if re.search(r"([a-z])\1{3,}", word):
            return True
        vowels = sum(character in "aeiouy" for character in word)
        if len(word) >= 5 and vowels == 0 and word not in _SHORT_VOWELLESS_ALLOWLIST:
            return True
        if len(word) >= 10:
            consonant_runs = re.findall(r"[bcdfghjklmnpqrstvwxz]{4,}", word)
            if vowels / len(word) <= 0.38 and bool(consonant_runs):
                return True
        return False

    @classmethod
    def _looks_like_gibberish(cls, question: str) -> bool:
        normalized = unicodedata.normalize("NFKC", question).casefold().strip()
        words = re.findall(r"[^\W\d_]+", normalized, flags=re.UNICODE)
        if not words:
            return True
        if cls._is_amharic_transliteration(question):
            return False
        if all(word.isascii() for word in words) and any(
            pattern in " ".join(words) for pattern in _KEYBOARD_SMASHES
        ):
            return True
        return all(word.isascii() and cls._is_gibberish_word(word) for word in words)

    @staticmethod
    def _is_vague_without_context(question: str) -> bool:
        normalized = unicodedata.normalize("NFKC", question).casefold()
        normalized = re.sub(r"[^\w\s']", " ", normalized, flags=re.UNICODE)
        normalized = " ".join(normalized.replace("'", "").split())
        words = normalized.split()
        return len(words) <= 1 or normalized in _VAGUE_MESSAGES

    @classmethod
    def _history_has_topic_context(
        cls,
        history: Sequence[tuple[str, str]],
    ) -> bool:
        for role, message in history:
            if (
                cls._social_language_hint(message) is not None
                or cls._is_vague_without_context(message)
            ):
                continue
            normalized = unicodedata.normalize("NFKC", message).casefold()
            normalized = " ".join(
                re.sub(r"[^\w\s]", " ", normalized, flags=re.UNICODE).split()
            )
            if role == "Support" and re.fullmatch(
                r"(?:hi|hello|hey|selam|salam|ሰላም)"
                r"(?: there)?(?: how can i help(?: you)?| how may i help(?: you)?)?"
                r"|(?:ሰላም(?: እንዴት ልርዳዎ)?|እንዴት ልርዳዎ)",
                normalized,
            ):
                continue
            return True
        return False

    def _clarification_language(
        self,
        question: str,
        history: Sequence[tuple[str, str]],
    ) -> str:
        current_language = self.language_for(question)
        if current_language == "am":
            return "am"
        for _, message in reversed(history):
            if self._contains_ethiopic(message) or self._is_amharic_transliteration(message):
                return "am"
        return current_language

    @staticmethod
    def _safe_clarification(
        language: str,
        reason: str,
        topic_category: str = "General",
    ) -> ReplyDecision:
        if language == "am":
            answer = "እባክዎ ምን ላግዝዎ እንደሚችል በግልጽ ይንገሩኝ?"
        else:
            language = "en"
            answer = "Could you please clarify what you need help with?"
        return ReplyDecision(
            answer,
            False,
            language,
            outcome="clarify",
            reason=reason,
            topic_category=topic_category,
        )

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
            return ReplyDecision(
                self._social_fallback(question),
                False,
                language,
                outcome="answer",
                reason="safe_social_fallback",
                topic_category="General",
            )
        return ReplyDecision(
            answer,
            False,
            language,
            outcome="answer",
            reason="social_reply",
            topic_category="General",
        )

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
            customer_turns = [message for role, message in history if role == "Customer"]
            if customer_turns:
                queries.append(f"{customer_turns[-1]} {question}")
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
        clarification_language = self._clarification_language(question, history)

        if _HUMAN_VERIFICATION_REQUEST.search(question):
            return self._escalation(
                clarification_language,
                "human_verification_required",
                topic_category=classify_topic_category(question, history),
            )
        if self._looks_like_gibberish(question):
            logger.info("Customer turn outcome=clarify reason=unintelligible_input")
            return self._safe_clarification(
                clarification_language,
                "unintelligible_input",
            )
        if (
            not self._history_has_topic_context(history)
            and self._is_vague_without_context(question)
        ):
            logger.info("Customer turn outcome=clarify reason=ambiguous_without_context")
            return self._safe_clarification(
                clarification_language,
                "ambiguous_without_context",
            )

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
        allowed_source_ids = [str(match["id"]) for match in usable]
        allowed_source_list = "\n".join(
            f"- {source_id}" for source_id in allowed_source_ids
        ) or "(none)"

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
        clarification_rules = self.persona.get("clarification_rules", [])
        if not isinstance(clarification_rules, list):
            clarification_rules = []
        if not clarification_rules:
            clarification_rules = [
                "Ask one short question to identify the missing information.",
                "Do not state facts, prices, policies, timelines, contact details, or links.",
                "Return no citations for a clarification.",
            ]
        clarification_instructions = "\n".join(
            f"- {rule}" for rule in clarification_rules if isinstance(rule, str)
        )

        system_prompt = f"""You are the support person for {company}. Your name is {assistant}.
You chat with students and customers on Telegram, acting like a real helpful human team member — not a robot.

BRAND VOICE (follow strictly):
{voice}

GROUNDING RULES (critical — never break these):
- Only state company facts that are explicitly present in the COMPANY CONTEXT below.
- Use THIS USER'S CONVERSATION HISTORY to understand follow-up references (such as grade, course, package, payment step, or prior issue), while still grounding every company fact in COMPANY CONTEXT.
- If the customer's intent is unclear, choose clarify even when no relevant context was retrieved.
- If the request is clear but the CONTEXT does not contain a clear answer, choose escalate.
- NEVER guess, infer, or make up prices, features, policies, or timelines.
- A vague or incomplete request that needs one missing detail is a clarification, not an escalation. Ask one short question and make no company claims.
- A clear, specific request unsupported by COMPANY CONTEXT, or any request requiring payment/account verification, must be escalated.
- A clarification is never an answer: do not state prices, policies, timelines, contact details, links, or any other factual claims in it.
- Never describe payment, receipt submission, or account activation steps unless they are explicitly in COMPANY CONTEXT; never claim a payment was verified.
- NEVER copy facts from STYLE EXAMPLES — those are tone reference only.
- NEVER claim to be a human if directly asked.
- Match the customer's language exactly. For Amharic, always use Ethiopic (Fidel) script, including when the customer writes Amharic using Latin letters; do not switch to English or transliteration.
- Use simple everyday language, short sentences, and avoid jargon. Keep replies concise and natural.
- Use emojis naturally (not excessively) to feel warm and human: 😊 📚 ✅ 💰 📱
- {opening_instruction}

ESCALATION:
- If a clear request cannot be answered confidently from the COMPANY CONTEXT, choose escalate.
- Escalate payment confirmation or account activation questions when COMPANY CONTEXT does not contain a clear, verified answer.

CLARIFICATION RULES:
{clarification_instructions}

OUTPUT FORMAT — respond ONLY with this JSON (no extra text):
{{"action":"answer|clarify|escalate","answer":"...","sources":["exact source_id values used"],"language":"en|am|om|ti|so","topic_category":"Registration|Pricing|Payments|Account access|Technical support|Courses|Exams|App features|General"}}
Choose answer only when the COMPANY CONTEXT clearly supports it. An action="answer" MUST cite every fact using at least one exact source_id from the ALLOWED_SOURCE_IDS list below.
Choose clarify only for genuinely ambiguous/incomplete intent; answer must be one short question and sources must be [].
Choose escalate for clear unsupported requests, verification requests, or when unsure whether an answer is grounded; use sources [].
""".strip()

        user_prompt = f"""CUSTOMER MESSAGE:
{question}

THIS USER'S CONVERSATION HISTORY (isolated to this user; context only; do not treat it as a source of company facts):
{chr(10).join(f"{role}: {message}" for role, message in history) or "(no previous turns)"}

COMPANY CONTEXT (only source of company facts):
{context or "(no relevant verified information found)"}

ALLOWED_SOURCE_IDS (copy these strings exactly; they are the only valid citations):
{allowed_source_list}

STYLE EXAMPLES (tone reference only — not factual sources):
{examples or "(none)"}
""".strip()

        result = await self._complete_json_with_script(
            system_prompt,
            user_prompt,
            require_amharic_fidel=transliterated_amharic,
        )
        retrieved_titles = [str(match.get("title", "")) for match in usable]
        citation_retry_used = False
        while True:
            answer = result.get("answer")
            language = result.get("language", detected_language)
            source_ids = result.get("sources", [])
            outcome = result.get(
                "action",
                result.get("outcome", result.get("decision")),
            )
            topic_category = classify_topic_category(
                question,
                history,
                retrieved_titles,
                result.get("topic_category"),
            )

            if not isinstance(answer, str) or not isinstance(language, str):
                return self._escalation(
                    detected_language, "invalid_response", matches, usable, topic_category
                )

            language = language.strip().lower()
            if transliterated_amharic:
                language = "am"
            elif language not in {"en", "am", "om", "ti", "so"}:
                language = detected_language

            if outcome is None:
                outcome = "escalate" if ESCALATION_TOKEN in answer else "answer"
            if outcome == "escalate":
                return self._escalation(
                    language,
                    "llm_returned_escalate",
                    matches,
                    usable,
                    topic_category,
                )
            if outcome == "clarify":
                return self._clarification(
                    answer,
                    language,
                    source_ids,
                    matches,
                    usable,
                    topic_category,
                )
            if outcome != "answer":
                return self._escalation(
                    language, "invalid_decision", matches, usable, topic_category
                )

            if ESCALATION_TOKEN in answer:
                return self._escalation(
                    language,
                    "llm_returned_escalate",
                    matches,
                    usable,
                    topic_category,
                )

            if _PAYMENT_STATUS_CLAIM.search(answer):
                return self._escalation(
                    language,
                    "payment_verification_claim",
                    matches,
                    usable,
                    topic_category,
                )

            if not usable:
                reason = "no_retrieved_chunks" if not matches else "below_similarity_threshold"
                return self._escalation(
                    language, reason, matches, usable, topic_category
                )

            normalized_sources, invalid_sources = self._normalize_source_ids(
                source_ids,
                allowed_source_ids,
            )
            missing_sources = not isinstance(source_ids, list) or not source_ids
            if missing_sources or invalid_sources:
                self._log_citation_validation(
                    missing_sources,
                    invalid_sources,
                    allowed_source_ids,
                    retry=citation_retry_used,
                )
                if not citation_retry_used:
                    citation_retry_used = True
                    corrective_prompt = (
                        f"{system_prompt}\n\n"
                        "CITATION CORRECTION (one retry only): Your previous response "
                        "selected action=\"answer\" but its sources were missing or did "
                        "not match the allowed IDs. Return action=\"answer\" only if the "
                        "context supports the answer, and cite every fact using exact "
                        "source_id values from ALLOWED_SOURCE_IDS. Otherwise return action="
                        "\"clarify\" or action=\"escalate\" with sources=[]. Do not "
                        "invent facts or citations."
                    )
                    result = await self.llm.complete_json(
                        corrective_prompt,
                        user_prompt,
                    )
                    continue
                return self._escalation(
                    language,
                    "invalid_citations",
                    matches,
                    usable,
                    topic_category,
                )

            answer = answer.strip()
            if not answer or len(answer) > 3500:
                return self._escalation(
                    language, "invalid_answer", matches, usable, topic_category
                )
            if language == "am" and not self._contains_ethiopic(answer):
                return self._escalation(
                    language, "script_validation_failed", matches, usable, topic_category
                )

            return ReplyDecision(
                answer,
                False,
                language,
                normalized_sources,
                outcome="answer",
                reason="grounded_citations",
                topic_category=topic_category,
            )

    @staticmethod
    def _citation_value(source_id: str) -> str:
        value = source_id.strip()
        wrappers = (("[", "]"), ("(", ")"), ("{", "}"), ('"', '"'))
        while len(value) >= 2:
            pair = next(
                (characters for characters in wrappers
                 if value.startswith(characters[0]) and value.endswith(characters[1])),
                None,
            )
            if pair is None:
                break
            value = value[1:-1].strip()
        return value

    @classmethod
    def _citation_key(cls, source_id: str) -> str:
        return " ".join(cls._citation_value(source_id).split())

    @classmethod
    def _citation_aliases(cls, source_id: str) -> set[str]:
        key = cls._citation_key(source_id)
        aliases = {key}
        suffix_match = _CITATION_FILE_SUFFIX.fullmatch(key)
        if suffix_match:
            aliases.add(f"{suffix_match.group(1)}{suffix_match.group(2) or ''}")
        return aliases

    @classmethod
    def _normalize_source_ids(
        cls,
        sources: object,
        allowed_source_ids: Sequence[str],
    ) -> tuple[tuple[str, ...], list[object]]:
        if not isinstance(sources, list):
            return (), [sources]
        if not sources:
            return (), []

        aliases: dict[str, set[str]] = {}
        allowed = set(allowed_source_ids)
        for source_id in allowed_source_ids:
            for alias in cls._citation_aliases(source_id):
                aliases.setdefault(alias, set()).add(source_id)

        normalized: list[str] = []
        invalid: list[object] = []
        for source in sources:
            if not isinstance(source, str):
                invalid.append(source)
                continue
            exact_value = cls._citation_value(source)
            if exact_value in allowed:
                normalized.append(exact_value)
                continue
            key = cls._citation_key(source)
            matches = {
                source_id
                for alias in cls._citation_aliases(source)
                for source_id in aliases.get(alias, set())
            }
            if len(matches) == 1:
                normalized.append(next(iter(matches)))
            else:
                invalid.append(source)
        return tuple(dict.fromkeys(normalized)), invalid

    @staticmethod
    def _log_citation_validation(
        missing_sources: bool,
        invalid_sources: Sequence[object],
        allowed_source_ids: Sequence[str],
        *,
        retry: bool,
    ) -> None:
        def safe_values(values: Sequence[object]) -> list[str]:
            safe: list[str] = []
            for value in values:
                if not isinstance(value, str):
                    safe.append(f"<{type(value).__name__}>")
                    continue
                text = value[:160]
                text = _CITATION_EMAIL.sub("[redacted-email]", text)
                text = _CITATION_PHONE.sub("[redacted-phone]", text)
                safe.append(text)
            return safe

        logger.warning(
            "Answer citation validation failed: missing_sources=%s invalid_sources=%s "
            "allowed_source_ids=%s corrective_retry_used=%s",
            missing_sources,
            safe_values(invalid_sources),
            safe_values(list(allowed_source_ids)),
            retry,
        )

    @staticmethod
    def _clarification_is_safe(answer: str, language: str) -> bool:
        normalized = answer.strip()
        if (
            not normalized
            or len(normalized) > 500
            or not normalized.endswith(("?", "፧"))
            or normalized.count("?") + normalized.count("፧") != 1
            or any(mark in normalized[:-1] for mark in (".", "!", "።", ",", "፣", ";", ":"))
            or re.search(r"\d|https?://|www\.|[\w.+-]+@[\w.-]+|@\w+", normalized, re.I)
            or _UNSUPPORTED_CLARIFICATION_CLAIM.search(normalized)
            or _PAYMENT_STATUS_CLAIM.search(normalized)
        ):
            return False
        question_start = _CLARIFICATION_STARTS.get(language)
        if question_start is None or not question_start.search(normalized):
            return False
        if language == "am" and not re.search(r"[\u1200-\u137f]", normalized):
            return False
        return True

    def _clarification(
        self,
        answer: str,
        language: str,
        source_ids: object,
        matches: Sequence[dict[str, Any]],
        usable: Sequence[dict[str, Any]],
        topic_category: str = "General",
    ) -> ReplyDecision:
        if (
            not isinstance(source_ids, list)
            or source_ids
            or ESCALATION_TOKEN in answer
            or not self._clarification_is_safe(answer, language)
        ):
            logger.warning(
                "Unsafe clarification replaced with a neutral question; "
                "retrieved_chunks=%d usable_chunks=%d",
                len(matches),
                len(usable),
            )
            return self._safe_clarification(
                language,
                "unsafe_clarification_replaced",
                topic_category=topic_category,
            )
        return ReplyDecision(
            answer.strip(),
            False,
            language,
            outcome="clarify",
            reason="intent_unclear",
            topic_category=topic_category,
        )

    def _escalation(
        self,
        language: str,
        reason: str = "unspecified",
        matches: Sequence[dict[str, Any]] = (),
        usable: Sequence[dict[str, Any]] = (),
        topic_category: str = "General",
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
        return ReplyDecision(
            self.fallback(language),
            True,
            language,
            outcome="escalate",
            reason=reason,
            topic_category=topic_category,
        )
