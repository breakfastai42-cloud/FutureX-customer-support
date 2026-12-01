from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from config.settings import Settings


class LLMClient:
    """Small async adapter for OpenAI and Google GenAI text and embedding APIs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._openai: Any = None
        self._google: Any = None

    def _get_openai(self) -> Any:
        if self._openai is None:
            from openai import AsyncOpenAI

            key = self.settings.openai_api_key.get_secret_value()
            if not key:
                raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
            self._openai = AsyncOpenAI(api_key=key)
        return self._openai

    def _get_google(self) -> Any:
        if self._google is None:
            from google import genai

            key = self.settings.google_api_key.get_secret_value()
            if not key:
                raise RuntimeError("GOOGLE_API_KEY is required when LLM_PROVIDER=google")
            self._google = genai.Client(api_key=key)
        return self._google

    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if self.settings.llm_provider == "openai":
            response = await self._get_openai().chat.completions.create(
                model=self.settings.openai_chat_model,
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            text = response.choices[0].message.content
        else:
            from google.genai import types

            response = await self._get_google().aio.models.generate_content(
                model=self.settings.google_chat_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            text = response.text
        if not text:
            raise RuntimeError("The configured LLM returned an empty response")
        try:
            result = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError("The configured LLM returned invalid JSON") from exc
        if not isinstance(result, dict):
            raise RuntimeError("The configured LLM response must be a JSON object")
        return result

    async def embed(
        self,
        texts: Sequence[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        if not texts:
            return []
        if self.settings.llm_provider == "openai":
            response = await self._get_openai().embeddings.create(
                model=self.settings.openai_embedding_model,
                input=list(texts),
            )
            return [list(item.embedding) for item in response.data]

        from google.genai import types

        response = await self._get_google().aio.models.embed_content(
            model=self.settings.google_embedding_model,
            contents=list(texts),
            config=types.EmbedContentConfig(task_type=task_type),
        )
        embeddings = response.embeddings
        if embeddings is None or len(embeddings) != len(texts):
            raise RuntimeError("Google GenAI returned an unexpected embedding count")
        vectors = [item.values for item in embeddings]
        if any(vector is None for vector in vectors):
            raise RuntimeError("Google GenAI returned an empty embedding")
        return [list(vector) for vector in vectors if vector is not None]

    async def close(self) -> None:
        if self._openai is not None:
            await self._openai.close()
        if self._google is not None:
            await self._google.aio.aclose()
