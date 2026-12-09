import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

from config.settings import Settings
from core.llm_client import LLMClient, _decode_json_object
from pydantic import SecretStr


class QuotaExceeded(Exception):
    code = 429


class ServiceUnavailable(Exception):
    code = 503


class DeadlineExceeded(Exception):
    code = 504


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
        self.assertLessEqual(options.timeout, 25_000)
        self.assertEqual(options.timeout, 20_000)
        self.assertEqual(options.retry_options.attempts, 1)

    def test_json_decoder_preserves_utf8_and_repairs_malformed_unicode_escape(self) -> None:
        amharic, amharic_repaired = _decode_json_object(
            '{"answer":"እንዴት ልርዳዎ?"}'
        )
        malformed, malformed_repaired = _decode_json_object(
            r'{"answer":"\u12G4"}'
        )

        self.assertEqual(amharic["answer"], "እንዴት ልርዳዎ?")
        self.assertFalse(amharic_repaired)
        self.assertEqual(malformed["answer"], r"\u12G4")
        self.assertTrue(malformed_repaired)

    def test_openai_sdk_timeout_and_retries_are_bounded(self) -> None:
        client = self.create_client()
        client.settings.llm_provider = "openai"
        client.settings.openai_api_key = SecretStr("openai-key")

        with patch("openai.AsyncOpenAI") as openai_client:
            client._get_openai()

        self.assertEqual(
            openai_client.call_args.kwargs,
            {"api_key": "openai-key", "timeout": 20.0, "max_retries": 0},
        )

    def test_default_google_models_include_fast_fallbacks(self) -> None:
        client = LLMClient(
            Settings(_env_file=None, llm_provider="google", google_api_key="key-1")
        )

        self.assertEqual(
            client._google_chat_models(),
            [
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-3-flash-preview",
                "gemini-4-hydrogen",
                "gemini-3.6-flash",
            ],
        )
        self.assertEqual(client.settings.llm_fallback_budget_seconds, 75.0)

    async def test_supported_chat_models_use_low_thinking_levels(self) -> None:
        from google.genai import types

        models = (
            ("gemini-3.6-flash", "MINIMAL"),
            ("gemini-3.5-flash-lite", "MINIMAL"),
            ("gemini-3.1-flash-lite", "MINIMAL"),
            ("gemini-3-flash-preview", "MINIMAL"),
            ("gemini-4-hydrogen", "LOW"),
            ("custom-model", None),
        )
        for model, level_name in models:
            with self.subTest(model=model):
                client = self.create_client()
                client.settings.google_chat_model = model
                client.settings.google_chat_fallback_models = ""
                configs = []

                class FakeModels:
                    async def generate_content(
                        self,
                        *,
                        model: str,
                        contents: str,
                        config: object,
                    ) -> SimpleNamespace:
                        configs.append(config)
                        return SimpleNamespace(text='{"answer":"ok"}')

                fake_client = SimpleNamespace(
                    aio=SimpleNamespace(models=FakeModels())
                )
                client._get_google = lambda slot, key: fake_client

                result = await client.complete_json("system", "question")

                self.assertEqual(result, {"answer": "ok"})
                self.assertIsNotNone(configs[0].response_schema)
                thinking_config = configs[0].thinking_config
                if level_name is None:
                    self.assertIsNone(thinking_config)
                else:
                    self.assertEqual(
                        thinking_config.thinking_level,
                        getattr(types.ThinkingLevel, level_name),
                    )

    async def test_malformed_google_json_retries_then_falls_back_to_next_model(self) -> None:
        client = self.create_client()
        client.settings.google_api_key2 = SecretStr("")
        client.settings.google_chat_model = "gemini-primary"
        client.settings.google_chat_fallback_models = "gemini-fallback"
        calls: list[str] = []
        responses = iter(
            [
                r'{"answer":"\u12G4"}',
                r'{"answer":"\u12G4"}',
                '{"answer":"እንዴት ልርዳዎ?"}',
            ]
        )
        configs: list[object] = []

        class FakeModels:
            async def generate_content(
                self,
                *,
                model: str,
                contents: str,
                config: object,
            ) -> SimpleNamespace:
                calls.append(model)
                configs.append(config)
                return SimpleNamespace(text=next(responses))

        fake_client = SimpleNamespace(aio=SimpleNamespace(models=FakeModels()))
        client._get_google = lambda slot, key: fake_client

        with self.assertLogs("core.llm_client", level="WARNING") as captured:
            result = await client.complete_json("system", "question")

        self.assertEqual(result, {"answer": "እንዴት ልርዳዎ?"})
        self.assertEqual(calls, ["gemini-primary", "gemini-primary", "gemini-fallback"])
        self.assertIn("previous output was malformed", configs[1].system_instruction)
        self.assertIn("retrying once", "\n".join(captured.output))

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

    async def test_budget_reaches_preview_after_slow_timeouts(self) -> None:
        client = self.create_client()
        client.settings.google_api_key2 = SecretStr("")
        client.settings.google_chat_model = "gemini-3.6-flash"
        client.settings.google_chat_fallback_models = (
            "gemini-3.5-flash-lite,gemini-3.1-flash-lite,"
            "gemini-3-flash-preview,gemini-4-hydrogen"
        )
        calls: list[str] = []
        timeouts: list[float] = []

        class FakeLoop:
            now = 100.0

            def time(self) -> float:
                return self.now

        loop = FakeLoop()

        @asynccontextmanager
        async def record_timeout(seconds: float):
            timeouts.append(seconds)
            yield

        async def generate(api_client: dict[str, object], model: str) -> str:
            calls.append(model)
            if model == "gemini-3.6-flash":
                loop.now += 20
                raise DeadlineExceeded("504 DEADLINE_EXCEEDED")
            if model == "gemini-3.5-flash-lite":
                loop.now += 1.1
                raise ServiceUnavailable("503 UNAVAILABLE")
            if model == "gemini-3.1-flash-lite":
                loop.now += 20
                raise TimeoutError("simulated attempt timeout")
            return f"success:{model}"

        fake_asyncio = SimpleNamespace(
            get_running_loop=lambda: loop,
            timeout=record_timeout,
        )
        with patch("core.llm_client.asyncio", fake_asyncio):
            answer = await client._with_google_fallback(
                generate,
                client._google_chat_models(),
                "chat completion",
            )

        self.assertEqual(answer, "success:gemini-3-flash-preview")
        self.assertEqual(
            calls,
            [
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-3-flash-preview",
            ],
        )
        self.assertEqual(len(timeouts), 4)
        for timeout in timeouts:
            self.assertGreaterEqual(timeout, 10)
            self.assertLessEqual(timeout, 25)

    async def test_fallback_does_not_start_an_attempt_with_under_ten_seconds_left(self) -> None:
        client = self.create_client()
        client.settings.google_api_key2 = SecretStr("")
        client.settings.llm_fallback_budget_seconds = 29
        calls: list[str] = []
        timeouts: list[float] = []

        class FakeLoop:
            now = 100.0

            def time(self) -> float:
                return self.now

        loop = FakeLoop()

        @asynccontextmanager
        async def record_timeout(seconds: float):
            timeouts.append(seconds)
            yield

        async def generate(api_client: dict[str, object], model: str) -> str:
            calls.append(model)
            loop.now += 20
            raise DeadlineExceeded("504 DEADLINE_EXCEEDED")

        fake_asyncio = SimpleNamespace(
            get_running_loop=lambda: loop,
            timeout=record_timeout,
        )
        with patch("core.llm_client.asyncio", fake_asyncio):
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                await client._with_google_fallback(
                    generate,
                    ["gemini-primary", "gemini-fallback"],
                    "chat completion",
                )

        self.assertEqual(calls, ["gemini-primary"])
        self.assertEqual(timeouts, [20])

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
