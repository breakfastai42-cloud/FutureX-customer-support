import asyncio
import unittest
from unittest.mock import patch

from config.settings import Settings
from core.llm_client import LLMClient
from pydantic import SecretStr


class QuotaExceeded(Exception):
    code = 429


class ServiceUnavailable(Exception):
    code = 503


class LLMClientFallbackTests(unittest.IsolatedAsyncioTestCase):
    def create_client(self) -> LLMClient:
        settings = Settings(
            _env_file=None,
            llm_provider="google",
            google_api_key="key-1",
            google_api_key2="key-2",
            google_chat_model="gemini-primary",
            google_chat_fallback_models="gemini-fallback,gemini-primary",
        )
        client = LLMClient(settings)
        client._get_google = lambda slot, key: {"slot": slot, "key": key}
        return client

    def test_google_sdk_timeout_and_retries_are_bounded(self) -> None:
        client = LLMClient(self.create_client().settings)

        with patch("google.genai.Client") as google_client:
            client._get_google(1, "key-1")

        options = google_client.call_args.kwargs["http_options"]
        self.assertGreaterEqual(options.timeout, 10_000)
        self.assertEqual(options.timeout, 35_000)
        self.assertEqual(options.retry_options.attempts, 1)

    def test_openai_sdk_timeout_and_retries_are_bounded(self) -> None:
        client = self.create_client()
        client.settings.llm_provider = "openai"
        client.settings.openai_api_key = SecretStr("openai-key")

        with patch("openai.AsyncOpenAI") as openai_client:
            client._get_openai()

        self.assertEqual(
            openai_client.call_args.kwargs,
            {"api_key": "openai-key", "timeout": 35.0, "max_retries": 0},
        )

    async def test_quota_exhaustion_tries_next_configured_key_first(self) -> None:
        client = self.create_client()
        calls: list[tuple[int, str]] = []

        async def generate(api_client: dict[str, object], model: str) -> str:
            calls.append((int(api_client["slot"]), model))
            if api_client["slot"] == 1:
                raise QuotaExceeded("RESOURCE_EXHAUSTED")
            return f"{api_client['key']}:{model}"

        answer = await client._with_google_fallback(
            generate, ["gemini-primary"], "chat completion"
        )

        self.assertEqual(answer, "key-2:gemini-primary")
        self.assertEqual(calls, [(1, "gemini-primary"), (2, "gemini-primary")])

    async def test_tries_fallback_model_after_all_keys_are_quota_exhausted(self) -> None:
        client = self.create_client()
        calls: list[tuple[int, str]] = []

        async def generate(api_client: dict[str, object], model: str) -> str:
            calls.append((int(api_client["slot"]), model))
            if model == "gemini-primary":
                raise QuotaExceeded("RESOURCE_EXHAUSTED")
            return f"{api_client['key']}:{model}"

        answer = await client._with_google_fallback(
            generate, client._google_chat_models(), "chat completion"
        )
        self.assertEqual(answer, "key-1:gemini-fallback")
        self.assertEqual(
            calls,
            [
                (1, "gemini-primary"),
                (2, "gemini-primary"),
                (1, "gemini-fallback"),
            ],
        )

    async def test_tries_fallback_model_after_service_unavailable(self) -> None:
        client = self.create_client()
        calls: list[tuple[int, str]] = []

        async def generate(api_client: dict[str, object], model: str) -> str:
            calls.append((int(api_client["slot"]), model))
            if model == "gemini-primary":
                raise ServiceUnavailable("503 UNAVAILABLE")
            return f"{api_client['key']}:{model}"

        answer = await client._with_google_fallback(
            generate, client._google_chat_models(), "chat completion"
        )

        self.assertEqual(answer, "key-1:gemini-fallback")
        self.assertEqual(
            calls,
            [
                (1, "gemini-primary"),
                (2, "gemini-primary"),
                (1, "gemini-fallback"),
            ],
        )

    async def test_timed_out_model_falls_back_without_waiting_for_sdk_retries(self) -> None:
        client = self.create_client()
        client.settings.llm_request_timeout_seconds = 0.02
        client.settings.llm_fallback_budget_seconds = 0.1
        client.settings.google_api_key2 = SecretStr("")
        calls: list[str] = []

        async def generate(api_client: dict[str, object], model: str) -> str:
            calls.append(model)
            if model == "gemini-primary":
                await asyncio.sleep(0.1)
            return f"success:{model}"

        answer = await client._with_google_fallback(
            generate,
            ["gemini-primary", "gemini-fallback"],
            "chat completion",
        )

        self.assertEqual(answer, "success:gemini-fallback")
        self.assertEqual(calls, ["gemini-primary", "gemini-fallback"])

    async def test_fallback_logs_safe_error_details_without_logging_api_keys(self) -> None:
        client = self.create_client()

        class SafeServiceUnavailable(Exception):
            code = 503

        async def generate(api_client: dict[str, object], model: str) -> str:
            if model == "gemini-primary":
                raise SafeServiceUnavailable("503 UNAVAILABLE api_key=key-1")
            return "success"

        with self.assertLogs("core.llm_client", level="WARNING") as captured:
            result = await client._with_google_fallback(
                generate,
                ["gemini-primary", "gemini-fallback"],
                "chat completion",
            )

        log_output = "\n".join(captured.output)
        self.assertEqual(result, "success")
        self.assertIn("SafeServiceUnavailable", log_output)
        self.assertIn("UNAVAILABLE", log_output)
        self.assertIn("[REDACTED]", log_output)
        self.assertNotIn("key-1", log_output)

    async def test_non_quota_errors_are_not_hidden_by_fallback(self) -> None:
        client = self.create_client()

        async def generate(api_client: dict[str, object], model: str) -> str:
            raise RuntimeError("invalid request api_key=key-1")

        with self.assertLogs("core.llm_client", level="WARNING") as captured:
            with self.assertRaisesRegex(RuntimeError, "invalid request") as raised:
                await client._with_google_fallback(
                    generate, ["gemini-primary", "gemini-fallback"], "chat completion"
                )
        self.assertNotIn("key-1", str(raised.exception))
        self.assertNotIn("key-1", "\n".join(captured.output))


if __name__ == "__main__":
    unittest.main()
