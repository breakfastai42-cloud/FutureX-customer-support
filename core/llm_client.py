from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from config.settings import Settings

logger = logging.getLogger(__name__)

_MIN_GOOGLE_ATTEMPT_TIMEOUT_SECONDS = 10.0
_GOOGLE_THINKING_LEVELS = {
    "gemini-3.6-flash": "MINIMAL",
    "gemini-3.5-flash-lite": "MINIMAL",
    "gemini-3.1-flash-lite": "MINIMAL",
    "gemini-3-flash-preview": "MINIMAL",
    "gemini-4-hydrogen": "LOW",
}


def _safe_error_message(error: Exception, api_keys: Sequence[tuple[int, str]]) -> str:
    message = str(error)
    for _, key in api_keys:
        if key:
            message = message.replace(key, "[REDACTED]")
    message = re.sub(
        r"(?i)(x-goog-api-key|api[_ -]?key|authorization)\s*[:=]\s*['\"]?[^\s,;'\"]+",
        r"\1=[REDACTED]",
        message,
    )
    return " ".join(message.split())[:300] or "No error message"


def _is_quota_exhausted(error: Exception) -> bool:
    code = getattr(error, "code", None)
    status_code = getattr(error, "status_code", None)
    message = str(error).upper()
    return (
        code == 429
        or status_code == 429
        or "RESOURCE_EXHAUSTED" in message
        or "QUOTA_EXCEEDED" in message
    )


def _is_model_unavailable(error: Exception) -> bool:
    code = getattr(error, "code", None)
    message = str(error).upper()
    return (
        code == 404
        or "MODEL_NOT_FOUND" in message
        or ("NOT_FOUND" in message and "MODEL" in message)
    )


def _is_transient_server_error(error: Exception) -> bool:
    codes = (getattr(error, "code", None), getattr(error, "status_code", None))
    message = str(error).upper()
    return any(isinstance(code, int) and 500 <= code < 600 for code in codes) or any(
        marker in message
        for marker in ("UNAVAILABLE", "INTERNAL_SERVER_ERROR", "DEADLINE_EXCEEDED")
    )


def _is_timeout(error: Exception) -> bool:
    return isinstance(error, TimeoutError) or "TIMED OUT" in str(error).upper()


class LLMClient:
    """Small async adapter for OpenAI and Google GenAI text and embedding APIs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._openai: Any = None
        self._google_clients: dict[int, Any] = {}

    def _get_openai(self) -> Any:
        if self._openai is None:
            from openai import AsyncOpenAI

            key = self.settings.openai_api_key.get_secret_value()
            if not key:
                raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
            self._openai = AsyncOpenAI(
                api_key=key,
                timeout=self.settings.llm_request_timeout_seconds,
                max_retries=0,
            )
        return self._openai

    def _google_api_keys(self) -> list[tuple[int, str]]:
        configured = (
            self.settings.google_api_key,
            self.settings.google_api_key2,
            self.settings.google_api_key3,
            self.settings.google_api_key4,
            self.settings.google_api_key5,
        )
        return [
            (slot, secret.get_secret_value())
            for slot, secret in enumerate(configured, start=1)
            if secret.get_secret_value()
        ]

    def _get_google(self, slot: int, key: str) -> Any:
        if slot not in self._google_clients:
            from google import genai
            from google.genai import types

            self._google_clients[slot] = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(
                    timeout=round(self.settings.llm_request_timeout_seconds * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._google_clients[slot]

    @staticmethod
    def _google_thinking_config(types: Any, model: str) -> Any | None:
        level_name = _GOOGLE_THINKING_LEVELS.get(model.casefold())
        if level_name is None:
            return None

        config_fields = getattr(types.GenerateContentConfig, "model_fields", None)
        if config_fields is None:
            config_fields = getattr(types.GenerateContentConfig, "__fields__", {})
        thinking_levels = getattr(types, "ThinkingLevel", None)
        thinking_config_type = getattr(types, "ThinkingConfig", None)
        thinking_level = getattr(thinking_levels, level_name, None)
        if (
            "thinking_config" not in config_fields
            or thinking_config_type is None
            or thinking_level is None
        ):
            return None
        return thinking_config_type(thinking_level=thinking_level)

    async def _with_google_fallback(
        self,
        operation: Callable[[Any, str], Awaitable[Any]],
        models: Sequence[str],
        operation_name: str,
    ) -> Any:
        api_keys = self._google_api_keys()
        if not api_keys:
            raise RuntimeError(
                "At least one GOOGLE_API_KEY through GOOGLE_API_KEY5 is required "
                "when LLM_PROVIDER=google"
            )
        if not models:
            raise RuntimeError(f"No Google models are configured for {operation_name}")

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.settings.llm_fallback_budget_seconds
        budget_exhausted = False
        for model_index, model in enumerate(models):
            for slot, key in api_keys:
                remaining = deadline - loop.time()
                if remaining < _MIN_GOOGLE_ATTEMPT_TIMEOUT_SECONDS:
                    logger.warning(
                        "Google %s fallback budget exhausted before model %s and key slot %s",
                        operation_name,
                        model,
                        slot,
                    )
                    budget_exhausted = True
                    break
                request_timeout = min(
                    self.settings.llm_request_timeout_seconds,
                    remaining,
                )
                try:
                    async with asyncio.timeout(request_timeout):
                        result = await operation(self._get_google(slot, key), model)
                    if model_index > 0 or slot != api_keys[0][0]:
                        logger.info(
                            "Google %s succeeded with fallback model %s and key slot %s",
                            operation_name,
                            model,
                            slot,
                        )
                    return result
                except Exception as exc:
                    retryable = (
                        _is_quota_exhausted(exc)
                        or _is_model_unavailable(exc)
                        or _is_transient_server_error(exc)
                        or _is_timeout(exc)
                    )
                    detail = "Request timed out" if _is_timeout(exc) else _safe_error_message(exc, api_keys)
                    logger.warning(
                        "Google %s failed for model %s and key slot %s (%s: %s)%s",
                        operation_name,
                        model,
                        slot,
                        type(exc).__name__,
                        detail,
                        "; trying a fallback" if retryable else "",
                    )
                    if not retryable:
                        raise RuntimeError(
                            f"Google {operation_name} failed for model {model} and "
                            f"key slot {slot} ({type(exc).__name__}: {detail})"
                        ) from None
            if budget_exhausted:
                break

        raise RuntimeError(
            f"Google {operation_name} exhausted configured API keys and models"
        ) from None

    def _google_chat_models(self) -> list[str]:
        configured = [
            self.settings.google_chat_model,
            *self.settings.google_chat_fallback_models.split(","),
        ]
        return list(dict.fromkeys(model.strip() for model in configured if model.strip()))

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

            async def generate(client: Any, model: str) -> Any:
                config_options: dict[str, Any] = {
                    "system_instruction": system_prompt,
                    "temperature": 0.1,
                    "response_mime_type": "application/json",
                }
                thinking_config = self._google_thinking_config(types, model)
                if thinking_config is not None:
                    config_options["thinking_config"] = thinking_config
                config = types.GenerateContentConfig(**config_options)
                response = await client.aio.models.generate_content(
                    model=model,
                    contents=user_prompt,
                    config=config,
                )
                return response.text

            text = await self._with_google_fallback(
                generate,
                self._google_chat_models(),
                "chat completion",
            )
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

        config = types.EmbedContentConfig(task_type=task_type)

        async def embed(client: Any, model: str) -> Any:
            return await client.aio.models.embed_content(
                model=model,
                contents=list(texts),
                config=config,
            )

        response = await self._with_google_fallback(
            embed,
            [self.settings.google_embedding_model],
            "embedding",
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
        for client in self._google_clients.values():
            await client.aio.aclose()
