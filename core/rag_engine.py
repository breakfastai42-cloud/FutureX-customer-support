import asyncio
import logging
import re
import uuid
from pathlib import Path
from typing import Any

import chromadb

from core.llm_client import LLMClient

logger = logging.getLogger(__name__)


class RAGEngine:
    def __init__(
        self,
        path: Path | None,
        llm: LLMClient,
        chunk_size: int = 900,
        overlap: int = 120,
    ) -> None:
        self.llm = llm
        self.chunk_size = chunk_size
        self.overlap = overlap
        if path is None:
            self.client = chromadb.EphemeralClient()
        else:
            path.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(path))
        self.knowledge = self.client.get_or_create_collection(
            "company_knowledge", metadata={"hnsw:space": "cosine"}
        )
        self.style = self.client.get_or_create_collection(
            "chat_style_examples", metadata={"hnsw:space": "cosine"}
        )

    def _chunks(self, text: str) -> list[str]:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        chunks: list[str] = []
        start = 0
        while start < len(cleaned):
            end = min(start + self.chunk_size, len(cleaned))
            if end < len(cleaned):
                boundary = cleaned.rfind(" ", start, end)
                if boundary > start:
                    end = boundary
            chunks.append(cleaned[start:end].strip())
            if end == len(cleaned):
                break
            start = max(start + 1, end - self.overlap)
        return chunks

    async def add_knowledge(self, title: str, content: str, source_id: str | None = None) -> str:
        source_id = source_id or str(uuid.uuid4())
        chunks = self._chunks(content)
        if not chunks:
            raise ValueError("Knowledge content must not be empty")
        existing = await asyncio.to_thread(
            self.knowledge.get,
            where={"source_id": source_id},
            include=["metadatas"],
        )
        old_ids = existing["ids"]
        ids = [f"{source_id}:{index}" for index in range(len(chunks))]
        for offset in range(0, len(chunks), 100):
            batch = chunks[offset : offset + 100]
            embeddings = await self.llm.embed(batch)
            batch_ids = ids[offset : offset + len(batch)]
            await asyncio.to_thread(
                self.knowledge.upsert,
                ids=batch_ids,
                documents=batch,
                embeddings=embeddings,
                metadatas=[{"source_id": source_id, "title": title} for _ in batch],
            )
        stale_ids = [item_id for item_id in old_ids if item_id not in ids]
        if stale_ids:
            await asyncio.to_thread(self.knowledge.delete, ids=stale_ids)
        return source_id

    async def sync_knowledge_directory(self, directory: Path) -> int:
        if not directory.is_dir():
            raise FileNotFoundError(f"Knowledge directory does not exist: {directory}")

        files = sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in {".txt", ".md"}
        )
        if not files:
            raise ValueError(f"No .txt or .md knowledge files found in {directory}")

        updated_count = 0
        for path in files:
            content = path.read_text(encoding="utf-8-sig").strip()
            if not content:
                logger.warning("Skipping empty starter knowledge file: %s", path.name)
                continue

            title = path.stem
            source_id = f"starter:{path.name}"
            chunks = self._chunks(content)
            existing = await asyncio.to_thread(
                self.knowledge.get,
                where={"source_id": source_id},
                include=["documents", "metadatas"],
            )
            current = sorted(
                zip(
                    existing["ids"],
                    existing["documents"] or [],
                    existing["metadatas"] or [],
                ),
                key=lambda item: int(item[0].rsplit(":", 1)[-1]),
            )
            current_chunks = [document for _, document, _ in current]
            same_title = all(
                (metadata or {}).get("title") == title
                for _, _, metadata in current
            )
            if current_chunks == chunks and same_title:
                continue

            await self.add_knowledge(title, content, source_id=source_id)
            updated_count += 1

        return updated_count

    async def delete_knowledge(self, source_id: str) -> None:
        await asyncio.to_thread(self.knowledge.delete, where={"source_id": source_id})

    async def retrieve(
        self,
        question: str,
        limit: int,
        query_variants: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        count = await asyncio.to_thread(self.knowledge.count)
        if not count:
            return []
        queries = list(dict.fromkeys(
            query.strip()
            for query in [question, *(query_variants or [])]
            if query.strip()
        ))
        query_embeddings = await self.llm.embed(
            queries,
            task_type="RETRIEVAL_QUERY",
        )
        result = await asyncio.to_thread(
            self.knowledge.query,
            query_embeddings=query_embeddings,
            n_results=min(limit, count),
            include=["documents", "metadatas", "distances"],
        )
        matches: dict[str, dict[str, Any]] = {}
        for ids, documents, metadatas, distances in zip(
            result["ids"] or [],
            result["documents"] or [],
            result["metadatas"] or [],
            result["distances"] or [],
        ):
            for item_id, document, metadata, distance in zip(
                ids,
                documents,
                metadatas,
                distances,
            ):
                similarity = 1.0 - float(distance)
                previous = matches.get(item_id)
                if previous is None or similarity > previous["similarity"]:
                    matches[item_id] = {
                        "id": item_id,
                        "text": document,
                        "title": (metadata or {}).get("title", ""),
                        "similarity": similarity,
                    }
        return sorted(
            matches.values(),
            key=lambda item: item["similarity"],
            reverse=True,
        )[:limit]

    async def retrieve_style(self, question: str, limit: int = 2) -> list[str]:
        count = await asyncio.to_thread(self.style.count)
        if not count:
            return []
        embedding = await self.llm.embed([question], task_type="RETRIEVAL_QUERY")
        result = await asyncio.to_thread(
            self.style.query,
            query_embeddings=embedding,
            n_results=min(limit, count),
            include=["documents"],
        )
        return result["documents"][0] if result["documents"] else []

    async def add_style_example(self, question: str, answer: str) -> str:
        document = f"Customer: {question}\nAgent: {answer}"
        embedding = await self.llm.embed([document])
        example_id = str(uuid.uuid4())
        await asyncio.to_thread(
            self.style.add,
            ids=[example_id],
            documents=[document],
            embeddings=embedding,
        )
        return example_id

    async def add_style_examples(self, examples: list[tuple[str, str]]) -> int:
        documents = [f"Customer: {question}\nAgent: {answer}" for question, answer in examples]
        if not documents:
            return 0
        for offset in range(0, len(documents), 100):
            batch = documents[offset : offset + 100]
            embeddings = await self.llm.embed(batch)
            await asyncio.to_thread(
                self.style.add,
                ids=[str(uuid.uuid4()) for _ in batch],
                documents=batch,
                embeddings=embeddings,
            )
        return len(documents)

    async def list_knowledge(self) -> list[dict[str, str]]:
        result = await asyncio.to_thread(
            self.knowledge.get,
            include=["documents", "metadatas"],
        )
        grouped: dict[str, dict[str, str]] = {}
        for document, metadata in zip(result["documents"] or [], result["metadatas"] or []):
            source_id = (metadata or {}).get("source_id", "")
            if not source_id:
                continue
            entry = grouped.setdefault(
                source_id,
                {"id": source_id, "title": (metadata or {}).get("title", ""), "content": ""},
            )
            entry["content"] = f"{entry['content']} {document}".strip()
        return sorted(grouped.values(), key=lambda item: item["title"].casefold())

