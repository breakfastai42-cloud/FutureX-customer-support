import json
from pathlib import Path

from core.rag_engine import RAGEngine
from database.db import Database


class LearningPipeline:
    def __init__(self, database: Database, rag: RAGEngine) -> None:
        self.database = database
        self.rag = rag

    async def log_message(self, chat_id: int, direction: str, message: str) -> int:
        return await self.database.log_message(chat_id, direction, message)

    async def record_incoming_message(
        self,
        chat_id: int,
        message_id: int,
        message: str,
    ) -> int | None:
        return await self.database.record_incoming_message(chat_id, message_id, message)

    async def record_human_outgoing(
        self,
        chat_id: int,
        answer: str,
        cooldown_minutes: int,
    ) -> None:
        pair = await self.database.record_human_outgoing(chat_id, answer, cooldown_minutes)
        if pair is not None:
            await self.rag.add_style_example(pair["question"], answer)

    async def approve_correction(
        self,
        feedback_id: int,
        answer: str,
        add_to_knowledge: bool,
    ) -> dict[str, object]:
        if not answer.strip():
            raise ValueError("An approved answer must not be empty")
        item = await self.database.get_feedback(feedback_id)
        if add_to_knowledge:
            await self.rag.add_knowledge(
                title=f"Approved customer service answer {feedback_id}",
                content=f"Question: {item['question']}\nAnswer: {answer.strip()}",
                source_id=f"feedback-{feedback_id}",
            )
        await self.rag.add_style_example(item["question"], answer.strip())
        await self.database.approve_feedback(feedback_id, answer.strip(), add_to_knowledge)
        return item

    async def save_human_escalation_reply(
        self, escalation_id: int, answer: str, add_to_knowledge: bool = False
    ) -> dict[str, object]:
        if not answer.strip():
            raise ValueError("A human reply must not be empty")
        item = await self.database.get_open_escalation(escalation_id)
        if add_to_knowledge:
            await self.rag.add_knowledge(
                title=f"Resolved customer question {escalation_id}",
                content=f"Question: {item['question']}\nAnswer: {answer.strip()}",
                source_id=f"escalation-{escalation_id}",
            )
        await self.rag.add_style_example(str(item["question"]), answer.strip())
        item = await self.database.record_human_reply(escalation_id, answer.strip())
        await self.database.approve_feedback(
            int(item["feedback_id"]),
            answer.strip(),
            add_to_knowledge,
        )
        return item

    async def export_approved(self, path: Path) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        records = await self.database.list_approved_feedback()
        with path.open("w", encoding="utf-8") as output:
            for record in records:
                output.write(
                    json.dumps(
                        {
                            "messages": [
                                {"role": "user", "content": record["question"]},
                                {"role": "assistant", "content": record["answer"]},
                            ]
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return len(records)

