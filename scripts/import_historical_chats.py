import argparse
import asyncio
import csv
import json
import logging
from pathlib import Path
from typing import Any

from config.settings import get_settings
from core.llm_client import LLMClient
from core.rag_engine import RAGEngine
from database.db import Database

logger = logging.getLogger(__name__)


def read_records(path: Path, question_column: str, answer_column: str) -> list[tuple[str, str]]:
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            rows: list[dict[str, Any]] = list(csv.DictReader(file))
    elif path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, dict):
            data = data.get("conversations", data.get("messages", []))
        if not isinstance(data, list):
            raise ValueError("JSON input must be an array or contain a conversations array")
        rows = [item for item in data if isinstance(item, dict)]
    else:
        raise ValueError("Input file must have a .csv or .json extension")

    examples: list[tuple[str, str]] = []
    for row_number, row in enumerate(rows, start=1):
        question = row.get(question_column)
        answer = row.get(answer_column)
        if not isinstance(question, str) or not isinstance(answer, str):
            logger.warning("Skipping row %s without text in the selected columns", row_number)
            continue
        question, answer = question.strip(), answer.strip()
        if question and answer:
            examples.append((question, answer))
    return examples


async def import_file(args: argparse.Namespace) -> None:
    examples = read_records(args.input, args.question_column, args.answer_column)
    if args.limit is not None:
        examples = examples[: args.limit]
    if not examples:
        raise ValueError("No usable customer/agent question-answer pairs were found")
    settings = get_settings()
    llm = LLMClient(settings)
    database_url = settings.database_url.get_secret_value().strip() or None
    database = Database(settings.database_path, database_url)
    await database.initialize()
    try:
        rag = RAGEngine(settings.chroma_path, llm, database=database)
        await rag.sync_persistent_data()
        count = await rag.add_style_examples(examples)
        logger.info("Imported %s historical chat examples into chat_style_examples", count)
    finally:
        await llm.close()
        await database.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import real customer/agent Q&A pairs as style-only examples."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--question-column", default="question")
    parser.add_argument("--answer-column", default="answer")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    asyncio.run(import_file(args))


if __name__ == "__main__":
    main()
