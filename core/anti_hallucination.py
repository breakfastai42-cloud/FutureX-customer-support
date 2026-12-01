"""
Anti-Hallucination engine — strictly grounds every reply in the RAG knowledge base.

Decision outcomes:
  escalate=False  → AI is confident, send the reply
  escalate=True   → AI does not know; send the configured holding reply and report to admin
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.llm_client import LLMClient
    from core.rag_engine import RAGEngine

ESCALATION_TOKEN = "[ESCALATE]"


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

    def fallback(self, language: str) -> str:
        messages = self.persona.get("fallback_messages", {})
        message = messages.get(language) or messages.get("en")
        return message if isinstance(message, str) and message else "Let me check that for you."

    async def answer(self, question: str, opening: bool = False) -> ReplyDecision:
        # Retrieve knowledge base chunks
        matches = await self.rag.retrieve(question, self.max_context_chunks)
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
        support_contact = self.persona.get("support_contact", "our support team")
        telegram_support = self.persona.get("telegram_support", "")

        system_prompt = f"""You are the support person for {company}. Your name is {assistant}.
You chat with students and customers on Telegram, acting like a real helpful human team member — not a robot.

BRAND VOICE (follow strictly):
{voice}

GROUNDING RULES (critical — never break these):
- Only state company facts that are explicitly present in the COMPANY CONTEXT below.
- If the CONTEXT does not contain a clear answer, output exactly: {ESCALATION_TOKEN}
- NEVER guess, infer, or make up prices, features, policies, or timelines.
- NEVER copy facts from STYLE EXAMPLES — those are tone reference only.
- NEVER claim to be a human if directly asked.
- Match the customer's language exactly (Amharic Fidel script, Amharic Latin, Afan Oromo, English, or mixed).
- Keep replies conversational and concise — not too long, not robotic.
- Use emojis naturally (not excessively) to feel warm and human: 😊 📚 ✅ 💰 📱
- {opening_instruction}

ESCALATION:
- If you are not confident in the answer, output exactly: {ESCALATION_TOKEN}
- For payment confirmation or account activation, always tell the customer to send their payment screenshot and details to {support_contact}{f' on Telegram: {telegram_support}' if telegram_support else ''}.

OUTPUT FORMAT — respond ONLY with this JSON (no extra text):
{{"answer":"...","sources":["exact context ids used"],"language":"en|am|om|ti|so"}}
If escalating: {{"answer":"{ESCALATION_TOKEN}","sources":[],"language":"en"}}
""".strip()

        user_prompt = f"""CUSTOMER MESSAGE:
{question}

COMPANY CONTEXT (only source of company facts):
{context or "(no relevant verified information found)"}

STYLE EXAMPLES (tone reference only — not factual sources):
{examples or "(none)"}
""".strip()

        result = await self.llm.complete_json(system_prompt, user_prompt)
        answer = result.get("answer")
        language = result.get("language", "en")
        source_ids = result.get("sources", [])

        if not isinstance(answer, str) or not isinstance(language, str):
            return self._escalation("en")

        language = language.strip().lower()
        if language not in {"en", "am", "om", "ti", "so"}:
            language = "en"

        # Escalate if the token appears anywhere in the answer
        if ESCALATION_TOKEN in answer:
            return self._escalation(language)

        # Escalate if no usable context was found (no grounding possible)
        if not usable:
            return self._escalation(language)

        # Validate that cited sources actually exist in the retrieved context
        if not isinstance(source_ids, list) or not source_ids:
            return self._escalation(language)

        allowed_ids = {m["id"] for m in usable}
        if any(not isinstance(s, str) or s not in allowed_ids for s in source_ids):
            return self._escalation(language)

        answer = answer.strip()
        if not answer or len(answer) > 3500:
            return self._escalation(language)

        return ReplyDecision(answer, False, language, tuple(source_ids))

    def _escalation(self, language: str) -> ReplyDecision:
        """Return a localized holding reply and mark the question for human handoff."""
        return ReplyDecision(self.fallback(language), True, language)
