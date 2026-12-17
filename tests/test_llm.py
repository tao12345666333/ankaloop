"""Tests for LLM client abstraction."""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from any_llm.types.completion import Reasoning

from ankaloop.auth import ApiKeyCommandError
from ankaloop.compaction import DEFAULT_OUTPUT_LIMIT
from ankaloop.config import ChatConfig, ModelConfig
from ankaloop.llm import (
    AnthropicClient,
    AnyLLMClient,
    ContextOverflowError,
    IncompleteStreamError,
    LLMResponse,
    OpenAIClient,
    OpenAIResponsesClient,
    ProviderErrorKind,
    classify_provider_error,
    create_llm_client,
    normalize_reasoning_effort,
)


def terminal_chunk(finish_reason="stop"):
    """Final streaming chunk carrying the provider's finish reason."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=None, reasoning=None, tool_calls=None),
                finish_reason=finish_reason,
            )
        ],
        usage=None,
    )


class TestLLMResponse:
    """Tests for LLMResponse dataclass."""

    def test_basic_response(self):
        resp = LLMResponse(content="Hello, world!")
        assert resp.content == "Hello, world!"
        assert resp.tool_calls is None

    def test_response_with_tool_calls(self):
        tool_calls = [{"id": "1", "name": "test", "arguments": "{}"}]
        resp = LLMResponse(content=None, tool_calls=tool_calls, stop_reason="tool_use")
        assert resp.tool_calls == tool_calls


class TestProviderErrors:
    """Tests for safe provider exception classification."""

    @pytest.mark.parametrize(
        ("status", "kind", "retryable"),
        [
            (401, ProviderErrorKind.AUTH, False),
            (400, ProviderErrorKind.INVALID_REQUEST, False),
            (429, ProviderErrorKind.RATE_LIMIT, True),
            (503, ProviderErrorKind.SERVER, True),
        ],
    )
    def test_classifies_http_statuses(self, status, kind, retryable):
        error = RuntimeError("secret provider response")
        error.status_code = status

        classified = classify_provider_error(error)

        assert classified.kind == kind
        assert classified.retryable is retryable
        assert "secret provider response" not in str(classified)

    def test_partial_stream_output_disables_retry(self):
        error = classify_provider_error(TimeoutError(), partial_output=True)

        assert error.kind == ProviderErrorKind.TIMEOUT
        assert error.retryable is False
        assert error.partial_output is True

    @pytest.mark.parametrize(
        ("wrapped", "kind"),
        [
            (httpx.ReadError("connection reset"), ProviderErrorKind.CONNECTION),
            (httpx.ReadTimeout("slow provider"), ProviderErrorKind.TIMEOUT),
        ],
    )
    def test_classifies_httpx_transport_errors(self, wrapped, kind):
        outer = RuntimeError("provider wrapper")
        outer.original_exception = wrapped

        classified = classify_provider_error(outer)

        assert classified.kind == kind
        assert classified.retryable is True


class TestCreateLLMClient:
    """Tests for create_llm_client factory."""

    def test_default_creates_openai_client(self):
        cfg = ChatConfig(model="gpt-5.5", api_key="test-key")
        client = create_llm_client(cfg)
        assert isinstance(client, OpenAIClient)

    def test_openai_type_creates_openai_client(self):
        cfg = ChatConfig(api_type="openai", model="gpt-5.5", api_key="test-key")
        client = create_llm_client(cfg)
        assert isinstance(client, OpenAIClient)

    @pytest.mark.parametrize("api_type", ["openai", "anthropic", "gmi"])
    def test_known_providers_disable_sdk_retries(self, api_type):
        cfg = ChatConfig(api_type=api_type, model="test-model", api_key="test-key")

        with patch("any_llm.AnyLLM.create") as create:
            create_llm_client(cfg)

        assert create.call_args.kwargs["max_retries"] == 0

    def test_openai_responses_type(self):
        cfg = ChatConfig(api_type="openai_responses", model="gpt-5.5", api_key="test-key")
        client = create_llm_client(cfg)
        assert isinstance(client, OpenAIResponsesClient)

    def test_anthropic_type(self):
        cfg = ChatConfig(api_type="anthropic", model="claude-sonnet-4-20250514", api_key="test-key")
        client = create_llm_client(cfg)
        assert isinstance(client, AnthropicClient)

    def test_any_llm_provider_type(self):
        cfg = ChatConfig(api_type="gmi", model="zai-org/GLM-5.2-FP8", api_key="test-key")
        client = create_llm_client(cfg)
        assert isinstance(client, AnyLLMClient)
        assert client.provider == "gmi"

    @pytest.mark.parametrize("api_type", ["openai", "openai_responses"])
    def test_openai_preserves_configured_base_url(self, api_type):
        base_url = "https://api-gateway.example.com/v1/openai"
        cfg = ChatConfig(
            api_type=api_type,
            base_url=base_url,
            model="test-model",
            api_key="test-key",
        )

        with patch("any_llm.AnyLLM.create") as create:
            create_llm_client(cfg)

        assert create.call_args.kwargs["api_base"] == base_url

    def test_none_config_uses_defaults(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.delenv("ANKA_API_TYPE", raising=False)

        client = create_llm_client(None)
        assert isinstance(client, OpenAIClient)

    def test_model_from_env_when_config_is_none(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("ANKA_CHAT_MODEL", "env-model")

        client = create_llm_client(None)
        assert client.model == "env-model"

    def test_model_from_env_when_config_omits_model(self, monkeypatch):
        monkeypatch.setenv("ANKA_CHAT_MODEL", "env-model")
        cfg = ChatConfig(api_key="test-key")

        client = create_llm_client(cfg)
        assert client.model == "env-model"

    def test_config_model_takes_precedence_over_env(self, monkeypatch):
        monkeypatch.setenv("ANKA_CHAT_MODEL", "env-model")
        cfg = ChatConfig(model="cfg-model", api_key="test-key")

        client = create_llm_client(cfg)
        assert client.model == "cfg-model"

    def test_model_default_when_no_config_or_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.delenv("ANKA_API_TYPE", raising=False)

        client = create_llm_client(None)
        assert client.model == "gpt-5.5"

    def test_api_key_command_resolves_key(self, monkeypatch):
        monkeypatch.setattr("ankaloop.llm.resolve_api_key_command", lambda command, ttl_seconds=None: "dynamic-key")
        cfg = ChatConfig(
            api_type="anthropic",
            model="test-model",
            api_key="static-key",
            api_key_command="get-token",
        )

        with patch("any_llm.AnyLLM.create") as create:
            create_llm_client(cfg)

        assert create.call_args.kwargs["api_key"] == "dynamic-key"

    def test_api_key_command_failure_falls_back_to_static_key(self, monkeypatch):
        def fail(command, ttl_seconds=None):
            raise ApiKeyCommandError("boom")

        monkeypatch.setattr("ankaloop.llm.resolve_api_key_command", fail)
        cfg = ChatConfig(
            api_type="anthropic",
            model="test-model",
            api_key="static-key",
            api_key_command="get-token",
        )

        with patch("any_llm.AnyLLM.create") as create:
            create_llm_client(cfg)

        assert create.call_args.kwargs["api_key"] == "static-key"

    def test_api_key_command_failure_without_static_key_raises(self, monkeypatch):
        def fail(command, ttl_seconds=None):
            raise ApiKeyCommandError("boom")

        monkeypatch.setattr("ankaloop.llm.resolve_api_key_command", fail)
        cfg = ChatConfig(api_type="anthropic", model="test-model", api_key_command="get-token")

        with pytest.raises(ApiKeyCommandError):
            create_llm_client(cfg)

    def test_auth_header_injected_into_default_headers(self, monkeypatch):
        monkeypatch.setattr("ankaloop.llm.resolve_api_key_command", lambda command, ttl_seconds=None: "dynamic-key")
        cfg = ChatConfig(
            api_type="anthropic",
            model="test-model",
            api_key_command="get-token",
            auth_header="Authorization: Bearer {api_key}",
        )

        with patch("any_llm.AnyLLM.create") as create:
            create_llm_client(cfg)

        headers = create.call_args.kwargs["default_headers"]
        assert headers["Authorization"] == "Bearer dynamic-key"

    def test_auth_header_overrides_same_named_extra_header(self):
        cfg = ChatConfig(
            api_type="anthropic",
            model="test-model",
            api_key="fresh-key",
            auth_header="Authorization: Bearer {api_key}",
            extra_headers={"Authorization": "Bearer stale-key", "X-Other": "kept"},
        )

        with patch("any_llm.AnyLLM.create") as create:
            create_llm_client(cfg)

        headers = create.call_args.kwargs["default_headers"]
        assert headers["Authorization"] == "Bearer fresh-key"
        assert headers["X-Other"] == "kept"

    def test_auth_header_without_resolved_key_raises(self):
        cfg = ChatConfig(
            api_type="anthropic",
            model="test-model",
            auth_header="Authorization: Bearer {api_key}",
        )

        with pytest.raises(ValueError, match="no API key"):
            create_llm_client(cfg)


class TestReasoningEffort:
    """Tests for reasoning_effort normalization and request injection."""

    def test_normalize_accepts_supported_levels(self):
        for level in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
            assert normalize_reasoning_effort(level) == level

    def test_normalize_strips_case_and_whitespace(self):
        assert normalize_reasoning_effort(" High ") == "high"

    def test_normalize_auto_and_unset_mean_provider_default(self):
        assert normalize_reasoning_effort(None) is None
        assert normalize_reasoning_effort("") is None
        assert normalize_reasoning_effort("auto") is None

    def test_normalize_rejects_unknown_level(self):
        with pytest.raises(ValueError, match="reasoning_effort"):
            normalize_reasoning_effort("extreme")

    def test_create_llm_client_uses_config_reasoning_effort(self):
        cfg = ChatConfig(model="gpt-5.5", api_key="test-key", reasoning_effort="high")

        client = create_llm_client(cfg)

        assert client.reasoning_effort == "high"

    def test_create_llm_client_reasoning_effort_env_fallback(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("ANKA_REASONING_EFFORT", "low")

        client = create_llm_client(None)

        assert client.reasoning_effort == "low"

    def test_create_llm_client_config_takes_precedence_over_env(self, monkeypatch):
        monkeypatch.setenv("ANKA_REASONING_EFFORT", "low")
        cfg = ChatConfig(model="gpt-5.5", api_key="test-key", reasoning_effort="high")

        client = create_llm_client(cfg)

        assert client.reasoning_effort == "high"

    def test_create_llm_client_rejects_invalid_reasoning_effort(self):
        cfg = ChatConfig(model="gpt-5.5", api_key="test-key", reasoning_effort="extreme")

        with pytest.raises(ValueError, match="reasoning_effort"):
            create_llm_client(cfg)

    def _capture_completion(self, client) -> dict:
        captured: dict = {}

        def completion(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="done", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )

        client.client.completion = completion
        return captured

    def test_chat_injects_configured_reasoning_effort(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gpt-5.5",
            reasoning_effort="high",
        )
        captured = self._capture_completion(client)

        client.chat([{"role": "user", "content": "hello"}])

        assert captured["reasoning_effort"] == "high"

    def test_chat_omits_reasoning_effort_by_default(self):
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        captured = self._capture_completion(client)

        client.chat([{"role": "user", "content": "hello"}])

        assert "reasoning_effort" not in captured

    def test_chat_call_kwargs_override_configured_effort(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gpt-5.5",
            reasoning_effort="high",
        )
        captured = self._capture_completion(client)

        client.chat([{"role": "user", "content": "hello"}], reasoning_effort="low")

        assert captured["reasoning_effort"] == "low"

    @pytest.mark.asyncio
    async def test_achat_injects_configured_reasoning_effort(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gpt-5.5",
            reasoning_effort="minimal",
        )
        captured: dict = {}

        async def acompletion(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="done", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )

        client.client.acompletion = acompletion

        await client.achat([{"role": "user", "content": "hello"}])

        assert captured["reasoning_effort"] == "minimal"

    def test_responses_client_maps_effort_to_reasoning_param(self):
        client = OpenAIResponsesClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gpt-5.5",
            reasoning_effort="high",
        )
        captured: dict = {}

        def responses(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(output=[], stop_reason="stop", usage=None)

        client.client.responses = responses

        client.chat([{"role": "user", "content": "hello"}])

        assert captured["reasoning"] == {"effort": "high"}

    def test_responses_client_omits_reasoning_by_default(self):
        client = OpenAIResponsesClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        captured: dict = {}

        def responses(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(output=[], stop_reason="stop", usage=None)

        client.client.responses = responses

        client.chat([{"role": "user", "content": "hello"}])

        assert "reasoning" not in captured


class TestReasoningAsContent:
    """Tests for the reasoning_as_content legacy knob wiring."""

    def test_create_llm_client_defaults_reasoning_as_content_off(self):
        cfg = ChatConfig(model="gpt-5.5", api_key="test-key")

        client = create_llm_client(cfg)

        assert client.reasoning_as_content is False

    def test_create_llm_client_passes_reasoning_as_content(self):
        cfg = ChatConfig(model="gpt-5.5", api_key="test-key", reasoning_as_content=True)

        client = create_llm_client(cfg)

        assert client.reasoning_as_content is True


class TestOpenAIClient:
    def test_client_creation(self):
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        assert client.model == "gpt-5.5"

    def test_rejects_oversized_request_before_provider_dispatch(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="tiny-model",
            model_config=ModelConfig(context_window=100, output_limit=20),
        )
        provider_called = False

        def completion(**_kwargs):
            nonlocal provider_called
            provider_called = True
            raise AssertionError("provider must not be called")

        client.client.completion = completion

        with pytest.raises(ContextOverflowError) as error:
            client.chat([{"role": "user", "content": "oversized " * 200}])

        assert error.value.kind == ProviderErrorKind.CONTEXT_OVERFLOW
        assert error.value.input_limit == 80
        assert error.value.output_reserve == 20
        assert error.value.retryable is False
        assert provider_called is False

    def test_request_guard_includes_tool_schemas(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="tiny-model",
            model_config=ModelConfig(context_window=200, output_limit=20),
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "large_tool",
                    "description": "schema " * 500,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

        with pytest.raises(ContextOverflowError):
            client.chat([{"role": "user", "content": "hello"}], tools=tools)

    @pytest.mark.parametrize("output_parameter", ["max_completion_tokens", "max_output_tokens"])
    def test_request_guard_reserves_native_output_limit_aliases(self, output_parameter):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="tiny-model",
            model_config=ModelConfig(context_window=100, output_limit=10),
        )
        client.client.completion = lambda **_kwargs: pytest.fail("provider must not be called")

        with pytest.raises(ContextOverflowError) as error:
            client.chat(
                [{"role": "user", "content": "input " * 30}],
                **{output_parameter: 90},
            )

        assert error.value.output_reserve == 90

    def test_request_model_override_does_not_reuse_default_model_limits(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="large-model",
            model_config=ModelConfig(
                model_id="large-model",
                context_window=1_000_000,
                output_limit=10,
            ),
        )
        client.client.completion = lambda **_kwargs: pytest.fail("provider must not be called")

        with (
            patch("ankaloop.llm.get_model_context_window", return_value=100),
            patch("ankaloop.llm.get_model_output_limit", return_value=20),
            pytest.raises(ContextOverflowError) as error,
        ):
            client.chat(
                [{"role": "user", "content": "oversized " * 200}],
                model="small-model",
            )

        assert error.value.context_window == 100
        assert error.value.output_reserve == 20

    @staticmethod
    def _capture_completion(client: OpenAIClient) -> dict:
        captured: dict = {}

        def completion(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="done", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )

        client.client.completion = completion
        return captured

    def test_chat_sends_configured_output_limit_when_caller_omits_one(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="test-model",
            model_config=ModelConfig(context_window=100_000, output_limit=4096),
        )
        captured = self._capture_completion(client)

        response = client.chat([{"role": "user", "content": "hello"}])

        assert captured["max_tokens"] == 4096
        assert response.content == "done"

    def test_chat_explicit_max_tokens_overrides_configured_default(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="test-model",
            model_config=ModelConfig(context_window=100_000, output_limit=4096),
        )
        captured = self._capture_completion(client)

        client.chat([{"role": "user", "content": "hello"}], max_tokens=123)

        assert captured["max_tokens"] == 123

    def test_chat_does_not_add_max_tokens_when_native_alias_given(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="test-model",
            model_config=ModelConfig(context_window=100_000, output_limit=4096),
        )
        captured = self._capture_completion(client)

        client.chat([{"role": "user", "content": "hello"}], max_completion_tokens=200)

        assert "max_tokens" not in captured
        assert captured["max_completion_tokens"] == 200

    @pytest.mark.asyncio
    async def test_achat_sends_configured_output_limit_when_caller_omits_one(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="test-model",
            model_config=ModelConfig(context_window=100_000, output_limit=4096),
        )
        captured: dict = {}

        async def acompletion(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="done", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )

        client.client.acompletion = acompletion

        await client.achat([{"role": "user", "content": "hello"}])

        assert captured["max_tokens"] == 4096

    def test_chat_preserves_tool_call_extra_content(self):
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        extra = {"google": {"thought_signature": "sig-abc"}}
        client.client.completion = lambda **_kwargs: SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="call_1",
                                function=SimpleNamespace(name="bash", arguments='{"command": "pwd"}'),
                                extra_content=extra,
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=None,
        )

        response = client.chat([{"role": "user", "content": "run pwd"}])

        assert response.tool_calls == [
            {
                "id": "call_1",
                "name": "bash",
                "arguments": '{"command": "pwd"}',
                "extra_content": extra,
            }
        ]

    def test_chat_captures_provider_usage(self):
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        client.client.completion = lambda **_kwargs: SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="done", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=120,
                completion_tokens=30,
                total_tokens=150,
                prompt_tokens_details=SimpleNamespace(cached_tokens=40),
            ),
        )

        response = client.chat([{"role": "user", "content": "hello"}])

        assert response.usage is not None
        assert response.usage.input_tokens == 80
        assert response.usage.prompt_tokens == 120
        assert response.usage.output_tokens == 30
        assert response.usage.total_tokens == 150
        assert response.usage.cached_input_tokens == 40

    def test_chat_keeps_reasoning_out_of_content_by_default(self):
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        client.client.completion = lambda **_kwargs: SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        reasoning=Reasoning(content="DeepSeek final answer"),
                        tool_calls=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

        response = client.chat([{"role": "user", "content": "hello"}])

        assert response.content == ""
        assert response.thinking == "DeepSeek final answer"

    def test_chat_uses_reasoning_as_content_when_legacy_mode_enabled(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gpt-5.5",
            reasoning_as_content=True,
        )
        client.client.completion = lambda **_kwargs: SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        reasoning=Reasoning(content="DeepSeek final answer"),
                        tool_calls=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

        response = client.chat([{"role": "user", "content": "hello"}])

        assert response.content == "DeepSeek final answer"
        assert response.thinking is None

    def test_chat_keeps_reasoning_hidden_when_content_present(self):
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        client.client.completion = lambda **_kwargs: SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Visible answer",
                        reasoning=Reasoning(content="Hidden reasoning"),
                        tool_calls=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

        response = client.chat([{"role": "user", "content": "hello"}])

        assert response.content == "Visible answer"
        assert response.thinking == "Hidden reasoning"

    def test_streaming_chat_separates_reasoning_by_default(self):
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        client.client.completion = lambda **_kwargs: iter(
            [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content=None,
                                reasoning=Reasoning(content="Deep"),
                                tool_calls=None,
                            ),
                            finish_reason=None,
                        )
                    ],
                    usage=None,
                ),
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content=None,
                                reasoning=Reasoning(content="Seek"),
                                tool_calls=None,
                            ),
                            finish_reason="stop",
                        )
                    ],
                    usage=None,
                ),
            ]
        )
        streamed_chunks = []
        reasoning_chunks = []

        response = client.chat(
            [{"role": "user", "content": "hello"}],
            stream_callback=streamed_chunks.append,
            reasoning_callback=reasoning_chunks.append,
        )

        # Reasoning streams on its own channel, never folded into content.
        assert streamed_chunks == []
        assert reasoning_chunks == ["Deep", "Seek"]
        assert response.content is None
        assert response.thinking == "DeepSeek"

    def test_streaming_chat_uses_reasoning_as_content_when_legacy_mode_enabled(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gpt-5.5",
            reasoning_as_content=True,
        )
        client.client.completion = lambda **_kwargs: iter(
            [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content=None,
                                reasoning=Reasoning(content="Deep"),
                                tool_calls=None,
                            ),
                            finish_reason=None,
                        )
                    ],
                    usage=None,
                ),
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(
                                content=None,
                                reasoning=Reasoning(content="Seek"),
                                tool_calls=None,
                            ),
                            finish_reason="stop",
                        )
                    ],
                    usage=None,
                ),
            ]
        )
        streamed_chunks = []
        reasoning_chunks = []

        response = client.chat(
            [{"role": "user", "content": "hello"}],
            stream_callback=streamed_chunks.append,
            reasoning_callback=reasoning_chunks.append,
        )

        # Legacy mode: reasoning flushes into the content stream, never to the
        # reasoning callback.
        assert streamed_chunks == ["DeepSeek"]
        assert reasoning_chunks == []
        assert response.content == "DeepSeek"
        assert response.thinking is None

    def test_streaming_chat_routes_think_tags_to_reasoning_callback(self):
        """<think> tags embedded in content stream to reasoning, not content."""
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")

        def delta_chunk(content):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=content, reasoning=None, tool_calls=None),
                        finish_reason=None,
                    )
                ],
                usage=None,
            )

        # Tag fragments straddle chunk boundaries on purpose.
        client.client.completion = lambda **_kwargs: iter(
            [
                delta_chunk("<th"),
                delta_chunk("ink>plan"),
                delta_chunk("ning</thi"),
                delta_chunk("nk>Answer"),
                terminal_chunk(),
            ]
        )
        streamed_chunks = []
        reasoning_chunks = []

        response = client.chat(
            [{"role": "user", "content": "hello"}],
            stream_callback=streamed_chunks.append,
            reasoning_callback=reasoning_chunks.append,
        )

        assert streamed_chunks == ["Answer"]
        assert reasoning_chunks == ["plan", "ning"]
        assert response.content == "Answer"
        assert response.thinking == "planning"

    def test_streaming_chat_without_reasoning_callback_passes_content_through(self):
        """Callers without a reasoning channel keep the legacy raw stream."""
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")

        def delta_chunk(content):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=content, reasoning=None, tool_calls=None),
                        finish_reason=None,
                    )
                ],
                usage=None,
            )

        client.client.completion = lambda **_kwargs: iter(
            [
                delta_chunk("<think>"),
                delta_chunk("plan"),
                delta_chunk("</think>"),
                delta_chunk("Answer"),
                terminal_chunk(),
            ]
        )
        streamed_chunks = []

        response = client.chat(
            [{"role": "user", "content": "hello"}],
            stream_callback=streamed_chunks.append,
        )

        assert streamed_chunks == ["<think>", "plan", "</think>", "Answer"]
        assert response.content == "Answer"
        assert response.thinking == "plan"

    def test_streaming_chat_raises_when_finish_reason_never_arrives(self):
        """A stream that ends without a finish reason is incomplete, not a final answer."""
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")

        def delta_chunk(content):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=content, reasoning=None, tool_calls=None),
                        finish_reason=None,
                    )
                ],
                usage=None,
            )

        client.client.completion = lambda **_kwargs: iter([delta_chunk("partial"), delta_chunk(" answer")])

        with pytest.raises(IncompleteStreamError) as error:
            client.chat([{"role": "user", "content": "hello"}], stream_callback=lambda _chunk: None)

        assert error.value.kind == ProviderErrorKind.INCOMPLETE_STREAM
        assert error.value.retryable is True

    def test_streaming_chat_keeps_finish_reason_after_terminal_chunk(self):
        """Metadata chunks after the terminal chunk must not blank the finish reason."""
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        client.client.completion = lambda **_kwargs: iter(
            [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="done", reasoning=None, tool_calls=None),
                            finish_reason="stop",
                        )
                    ],
                    usage=None,
                ),
                # Trailing metadata chunk with no finish reason of its own.
                terminal_chunk(finish_reason=None),
            ]
        )

        response = client.chat([{"role": "user", "content": "hello"}], stream_callback=lambda _chunk: None)

        assert response.content == "done"
        assert response.stop_reason == "stop"

    @pytest.mark.asyncio
    async def test_achat_streaming_raises_when_finish_reason_never_arrives(self):
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")

        async def acompletion(**_kwargs):
            async def events():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="partial", reasoning=None, tool_calls=None),
                            finish_reason=None,
                        )
                    ],
                    usage=None,
                )

            return events()

        client.client.acompletion = acompletion

        with pytest.raises(IncompleteStreamError):
            await client.achat([{"role": "user", "content": "hello"}], stream_callback=lambda _chunk: None)

    def test_chat_omits_max_tokens_when_model_output_limit_unknown(self):
        """Unknown models send no cap instead of the silent DEFAULT_OUTPUT_LIMIT cutoff."""
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gateway-model-no-limit",
        )
        captured = self._capture_completion(client)

        with patch("ankaloop.llm.resolve_model_output_limit", return_value=None):
            client.chat([{"role": "user", "content": "hello"}])

        assert "max_tokens" not in captured

    def test_chat_warns_once_per_unknown_model(self, caplog):
        import ankaloop.llm as llm_module

        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gateway-model-warn-once",
        )
        self._capture_completion(client)
        llm_module._unknown_output_limit_warned.discard(("gateway-model-warn-once", "openai"))

        with (
            patch("ankaloop.llm.resolve_model_output_limit", return_value=None),
            caplog.at_level("WARNING", logger="ankaloop.llm"),
        ):
            client.chat([{"role": "user", "content": "hello"}])
            client.chat([{"role": "user", "content": "again"}])

        warnings = [r for r in caplog.records if r.name == "ankaloop.llm" and "gateway-model-warn-once" in r.message]
        assert len(warnings) == 1
        assert "output_limit" in warnings[0].message

    def test_chat_anthropic_unknown_model_sends_fallback_output_limit(self, caplog):
        """Anthropic requires max_tokens: unknown models get the 32K fallback, not any-llm's 8192."""
        import ankaloop.llm as llm_module

        client = AnthropicClient(
            api_key="test-key",
            model="claude-gateway-model-no-limit",
            base_url="https://anthropic-gateway.example.com",
        )
        captured = self._capture_completion(client)
        llm_module._unknown_output_limit_warned.discard(("claude-gateway-model-no-limit", "anthropic"))

        with (
            patch("ankaloop.llm.resolve_model_output_limit", return_value=None),
            caplog.at_level("WARNING", logger="ankaloop.llm"),
        ):
            client.chat([{"role": "user", "content": "hello"}])

        assert captured["max_tokens"] == DEFAULT_OUTPUT_LIMIT
        warnings = [
            r for r in caplog.records if r.name == "ankaloop.llm" and "claude-gateway-model-no-limit" in r.message
        ]
        assert len(warnings) == 1
        assert str(DEFAULT_OUTPUT_LIMIT) in warnings[0].message
        assert "output_limit" in warnings[0].message

    def test_chat_anthropic_known_model_sends_resolved_limit(self):
        """The Anthropic fallback only applies when no source knows the model."""
        client = AnthropicClient(
            api_key="test-key",
            model="claude-gateway-model-known",
            base_url="https://anthropic-gateway.example.com",
        )
        captured = self._capture_completion(client)

        with patch("ankaloop.llm.resolve_model_output_limit", return_value=64000):
            client.chat([{"role": "user", "content": "hello"}])

        assert captured["max_tokens"] == 64000

    def test_chat_raises_clear_error_when_choices_missing(self):
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        client.client.completion = lambda **_kwargs: SimpleNamespace(
            choices=None,
            usage=None,
        )

        with pytest.raises(ValueError, match="without choices"):
            client.chat([{"role": "user", "content": "hello"}])


class TestOpenAIResponsesClient:
    def test_client_creation(self):
        client = OpenAIResponsesClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        assert client.model == "gpt-5.5"

    def test_rejects_oversized_request_before_responses_dispatch(self):
        client = OpenAIResponsesClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="tiny-model",
            model_config=ModelConfig(context_window=100, output_limit=20),
        )
        provider_called = False

        def responses(**_kwargs):
            nonlocal provider_called
            provider_called = True
            raise AssertionError("provider must not be called")

        client.client.responses = responses

        with pytest.raises(ContextOverflowError):
            client.chat([{"role": "user", "content": "oversized " * 200}])

        assert provider_called is False

    def test_request_guard_reserves_native_max_output_tokens(self):
        client = OpenAIResponsesClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="tiny-model",
            model_config=ModelConfig(context_window=100, output_limit=10),
        )
        client.client.responses = lambda **_kwargs: pytest.fail("provider must not be called")

        with pytest.raises(ContextOverflowError) as error:
            client.chat(
                [{"role": "user", "content": "input " * 30}],
                max_output_tokens=90,
            )

        assert error.value.output_reserve == 90

    def test_responses_captures_provider_usage(self):
        client = OpenAIResponsesClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        client.client.responses = lambda **_kwargs: SimpleNamespace(
            output=[],
            stop_reason="stop",
            usage=SimpleNamespace(
                input_tokens=200,
                output_tokens=50,
                total_tokens=250,
                input_tokens_details=SimpleNamespace(cached_tokens=80),
            ),
        )

        response = client.chat([{"role": "user", "content": "hello"}])

        assert response.usage is not None
        assert response.usage.input_tokens == 120
        assert response.usage.prompt_tokens == 200
        assert response.usage.output_tokens == 50
        assert response.usage.cached_input_tokens == 80

    def test_responses_converts_tool_history(self):
        messages = [
            {"role": "user", "content": "read it"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "contents"},
        ]

        converted = OpenAIResponsesClient._convert_messages(messages)

        assert converted == [
            {"role": "user", "content": "read it"},
            {
                "type": "function_call",
                "call_id": "call-1",
                "name": "read_file",
                "arguments": '{"path":"a.py"}',
            },
            {"type": "function_call_output", "call_id": "call-1", "output": "contents"},
        ]

    def test_responses_streams_and_forwards_options(self):
        client = OpenAIResponsesClient.__new__(OpenAIResponsesClient)
        client.model = "gpt-5.5"
        captured = {}
        completed = SimpleNamespace(output=[], status="completed", usage=None)

        def responses(**kwargs):
            captured.update(kwargs)
            return iter(
                [
                    SimpleNamespace(type="response.output_text.delta", delta="done"),
                    SimpleNamespace(type="response.completed", response=completed),
                ]
            )

        client.client = SimpleNamespace(responses=responses)
        chunks = []

        response = client.chat(
            [{"role": "user", "content": "hello"}],
            stream_callback=chunks.append,
            model="gpt-5",
            max_tokens=123,
            temperature=0.2,
        )

        assert chunks == ["done"]
        assert response.stop_reason == "completed"
        assert captured["model"] == "gpt-5"
        assert captured["max_output_tokens"] == 123
        assert captured["temperature"] == 0.2
        assert captured["stream"] is True
        assert captured["allow_running_loop"] is True

    def test_parse_response_extracts_reasoning_as_thinking(self):
        client = OpenAIResponsesClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        completed = SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="reasoning",
                    summary=[SimpleNamespace(type="summary_text", text="weighing options")],
                    content=None,
                ),
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text="answer")],
                ),
            ],
            status="completed",
            usage=None,
        )
        client.client = SimpleNamespace(responses=lambda **_kwargs: completed)

        response = client.chat([{"role": "user", "content": "hello"}])

        assert response.content == "answer"
        assert response.thinking == "weighing options"

    def test_streaming_routes_reasoning_summary_deltas(self):
        client = OpenAIResponsesClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")
        completed = SimpleNamespace(output=[], status="completed", usage=None)

        def responses(**_kwargs):
            return iter(
                [
                    SimpleNamespace(type="response.reasoning_summary_text.delta", delta="thinking..."),
                    SimpleNamespace(type="response.output_text.delta", delta="done"),
                    SimpleNamespace(type="response.completed", response=completed),
                ]
            )

        client.client = SimpleNamespace(responses=responses)
        chunks = []
        reasoning_chunks = []

        client.chat(
            [{"role": "user", "content": "hello"}],
            stream_callback=chunks.append,
            reasoning_callback=reasoning_chunks.append,
        )

        assert chunks == ["done"]
        assert reasoning_chunks == ["thinking..."]

    def test_responses_stream_without_completed_event_raises_incomplete_stream(self):
        """A Responses stream ending without a terminal event is an incomplete stream."""
        client = OpenAIResponsesClient(base_url="https://api.openai.com/v1", api_key="test-key", model="gpt-5.5")

        def responses(**_kwargs):
            return iter([SimpleNamespace(type="response.output_text.delta", delta="partial")])

        client.client = SimpleNamespace(responses=responses)

        with pytest.raises(IncompleteStreamError) as error:
            client.chat([{"role": "user", "content": "hello"}], stream_callback=lambda _chunk: None)

        assert error.value.kind == ProviderErrorKind.INCOMPLETE_STREAM
        assert error.value.retryable is True

    @staticmethod
    def _responses_client_with_limit(output_limit: int) -> OpenAIResponsesClient:
        client = OpenAIResponsesClient.__new__(OpenAIResponsesClient)
        client.model = "gpt-5.5"
        client._model_config = ModelConfig(context_window=100_000, output_limit=output_limit)
        client._provider_id = "openai"
        client._request_limit_cache = {}
        return client

    def test_responses_sends_configured_output_limit_when_caller_omits_one(self):
        client = self._responses_client_with_limit(4096)
        captured: dict = {}
        completed = SimpleNamespace(output=[], status="completed", usage=None)

        def responses(**kwargs):
            captured.update(kwargs)
            return completed

        client.client = SimpleNamespace(responses=responses)

        client.chat([{"role": "user", "content": "hello"}])

        assert captured["max_output_tokens"] == 4096

    @pytest.mark.asyncio
    async def test_responses_achat_sends_configured_output_limit_when_caller_omits_one(self):
        client = self._responses_client_with_limit(4096)
        captured: dict = {}
        completed = SimpleNamespace(output=[], status="completed", usage=None)

        async def aresponses(**kwargs):
            captured.update(kwargs)
            return completed

        client.client = SimpleNamespace(aresponses=aresponses)

        await client.achat([{"role": "user", "content": "hello"}])

        assert captured["max_output_tokens"] == 4096

    def _timeout_test_client(self, request_timeout: float) -> OpenAIResponsesClient:
        client = OpenAIResponsesClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="test-model",
            request_timeout=request_timeout,
        )
        return client

    def test_forwards_configured_timeout_when_nonstreaming(self):
        client = self._timeout_test_client(42)
        captured: dict = {}

        def responses(**kwargs):
            captured.update(kwargs)

            def events():
                yield SimpleNamespace(type="response.completed", response=SimpleNamespace(output=[], usage=None))

            return events()

        client.client.responses = responses

        client.chat([{"role": "user", "content": "hello"}])

        assert captured["timeout"] == 42

    def test_omits_timeout_when_streaming(self):
        client = self._timeout_test_client(42)
        captured: dict = {}

        def responses(**kwargs):
            captured.update(kwargs)

            def events():
                yield SimpleNamespace(type="response.completed", response=SimpleNamespace(output=[], usage=None))

            return events()

        client.client.responses = responses

        client.chat([{"role": "user", "content": "hello"}], stream_callback=lambda _chunk: None)

        assert "timeout" not in captured

    @pytest.mark.asyncio
    async def test_achat_forwards_configured_timeout_when_nonstreaming(self):
        client = self._timeout_test_client(42)
        captured: dict = {}

        async def aresponses(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(output=[], usage=None, stop_reason=None, status=None)

        client.client.aresponses = aresponses

        await client.achat([{"role": "user", "content": "hello"}])

        assert captured["timeout"] == 42

    @pytest.mark.asyncio
    async def test_achat_omits_timeout_when_streaming(self):
        client = self._timeout_test_client(42)
        captured: dict = {}

        async def aresponses(**kwargs):
            captured.update(kwargs)

            async def events():
                yield SimpleNamespace(type="response.completed", response=SimpleNamespace(output=[], usage=None))

            return events()

        client.client.aresponses = aresponses

        await client.achat([{"role": "user", "content": "hello"}], stream_callback=lambda _chunk: None)

        assert "timeout" not in captured


class TestAnthropicClient:
    def test_client_creation(self):
        client = AnthropicClient(api_key="test-key", model="claude-sonnet-4-20250514")
        assert client.model == "claude-sonnet-4-20250514"

    def test_anthropic_uses_normalized_any_llm_usage(self):
        client = AnthropicClient.__new__(AnthropicClient)
        client.model = "claude-sonnet-4-20250514"
        client.provider = "anthropic"
        client.client = SimpleNamespace(
            completion=lambda **_kwargs: SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="done", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=140,
                    completion_tokens=20,
                    total_tokens=160,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=30),
                ),
            )
        )

        response = client.chat([{"role": "user", "content": "hello"}])

        assert response.usage is not None
        assert response.usage.input_tokens == 110
        assert response.usage.prompt_tokens == 140
        assert response.usage.output_tokens == 20
        assert response.usage.cached_input_tokens == 30


class TestNonstreamingRequestTimeout:
    """Tests for explicit per-request timeout forwarding on non-streaming calls.

    The Anthropic SDK rejects non-streaming requests whose max_tokens could
    exceed its default 10-minute budget unless an explicit timeout is given,
    so native-timeout providers receive the configured request timeout.
    """

    @staticmethod
    def _capture_completion(client) -> dict:
        captured: dict = {}

        def completion(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="done", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )

        client.client.completion = completion
        return captured

    def test_chat_forwards_configured_timeout_when_nonstreaming(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="test-model",
            request_timeout=42,
        )
        captured = self._capture_completion(client)

        client.chat([{"role": "user", "content": "hello"}])

        assert captured["timeout"] == 42

    def test_chat_defaults_to_600_without_configured_timeout(self):
        client = OpenAIClient(base_url="https://api.openai.com/v1", api_key="test-key", model="test-model")
        captured = self._capture_completion(client)

        client.chat([{"role": "user", "content": "hello"}])

        assert captured["timeout"] == 600.0

    def test_chat_omits_timeout_when_streaming(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="test-model",
            request_timeout=42,
        )
        captured: dict = {}

        def completion(**kwargs):
            captured.update(kwargs)
            return iter(
                [
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(content="done", tool_calls=None),
                                finish_reason="stop",
                            )
                        ],
                        usage=None,
                    )
                ]
            )

        client.client.completion = completion

        client.chat([{"role": "user", "content": "hello"}], stream_callback=lambda _chunk: None)

        assert "timeout" not in captured

    def test_chat_caller_supplied_timeout_wins(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="test-model",
            request_timeout=42,
        )
        captured = self._capture_completion(client)

        client.chat([{"role": "user", "content": "hello"}], timeout=7)

        assert captured["timeout"] == 7

    def test_chat_omits_timeout_for_providers_without_native_support(self):
        client = AnyLLMClient.__new__(AnyLLMClient)
        client.model = "test-model"
        client.provider = "lmstudio"
        client._request_timeout = 42
        captured: dict = {}

        def completion(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="done", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )

        client.client = SimpleNamespace(completion=completion, TIMEOUT_SUPPORT="unsupported")

        client.chat([{"role": "user", "content": "hello"}])

        assert "timeout" not in captured

    @pytest.mark.asyncio
    async def test_achat_forwards_configured_timeout_when_nonstreaming(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="test-model",
            request_timeout=42,
        )
        captured: dict = {}

        async def acompletion(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="done", tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )

        client.client.acompletion = acompletion

        await client.achat([{"role": "user", "content": "hello"}])

        assert captured["timeout"] == 42

    @pytest.mark.asyncio
    async def test_achat_omits_timeout_when_streaming(self):
        client = OpenAIClient(
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="test-model",
            request_timeout=42,
        )
        captured: dict = {}

        async def acompletion(**kwargs):
            captured.update(kwargs)

            async def chunks():
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="done", tool_calls=None),
                            finish_reason="stop",
                        )
                    ],
                    usage=None,
                )

            return chunks()

        client.client.acompletion = acompletion

        await client.achat([{"role": "user", "content": "hello"}], stream_callback=lambda _chunk: None)

        assert "timeout" not in captured

    @pytest.mark.parametrize("api_type", ["openai", "anthropic", "gmi", "openai_responses"])
    def test_create_llm_client_wires_request_timeout(self, api_type):
        cfg = ChatConfig(api_type=api_type, model="test-model", api_key="test-key", request_timeout_seconds=33)

        client = create_llm_client(cfg)

        assert client._request_timeout == 33


class TestRequestHeaders:
    """Tests for provider request header injection (app attribution)."""

    def test_openrouter_endpoint_injects_attribution_headers(self):
        cfg = ChatConfig(
            api_type="openai",
            base_url="https://openrouter.ai/api/v1",
            model="test-model",
            api_key="test-key",
        )
        client = create_llm_client(cfg)
        headers = client.client.client.default_headers
        assert headers["HTTP-Referer"] == "https://github.com/tao12345666333/ankaloop"
        assert headers["X-OpenRouter-Title"] == "AnkaLoop"
        assert headers["X-OpenRouter-Categories"] == "personal-agent,cli-agent"

    def test_non_openrouter_endpoint_gets_no_attribution_headers(self):
        cfg = ChatConfig(api_type="openai", model="test-model", api_key="test-key")
        client = create_llm_client(cfg)
        headers = client.client.client.default_headers
        assert "HTTP-Referer" not in headers
        assert "X-OpenRouter-Title" not in headers

    def test_explicit_headers_override_attribution_defaults(self):
        cfg = ChatConfig(
            api_type="openai",
            base_url="https://openrouter.ai/api/v1",
            model="test-model",
            api_key="test-key",
            extra_headers={"HTTP-Referer": "https://myapp.example", "X-Custom": "yes"},
        )
        client = create_llm_client(cfg)
        headers = client.client.client.default_headers
        assert headers["HTTP-Referer"] == "https://myapp.example"
        assert headers["X-Custom"] == "yes"
        # title still defaulted since not explicitly set
        assert headers["X-OpenRouter-Title"] == "AnkaLoop"

    def test_default_headers_carry_global_user_agent(self):
        cfg = ChatConfig(api_type="openai", model="test-model", api_key="test-key")
        client = create_llm_client(cfg)
        headers = client.client.client.default_headers
        assert headers["User-Agent"].startswith("AnkaLoop/")

    def test_extra_headers_override_global_user_agent(self):
        cfg = ChatConfig(
            api_type="openai",
            model="test-model",
            api_key="test-key",
            extra_headers={"User-Agent": "CustomAgent/1.0"},
        )
        client = create_llm_client(cfg)
        headers = client.client.client.default_headers
        assert headers["User-Agent"] == "CustomAgent/1.0"

    def test_responses_client_default_headers_carry_global_user_agent(self):
        cfg = ChatConfig(api_type="openai_responses", model="test-model", api_key="test-key")
        client = create_llm_client(cfg)
        headers = client.client.client.default_headers
        assert headers["User-Agent"].startswith("AnkaLoop/")

    def test_env_overrides_attribution_defaults(self, monkeypatch):
        monkeypatch.setenv("ANKA_APP_URL", "https://example.com")
        monkeypatch.setenv("ANKA_APP_NAME", "MyApp")
        monkeypatch.setenv("ANKA_APP_CATEGORIES", "")
        from ankaloop.llm import _build_request_headers

        headers = _build_request_headers(
            base_url="https://openrouter.ai/api/v1",
            api_type=None,
            extra_headers=None,
        )
        assert headers["HTTP-Referer"] == "https://example.com"
        assert headers["X-OpenRouter-Title"] == "MyApp"
        assert "X-OpenRouter-Categories" not in headers


class TestLLMClientAclose:
    """Tests for deterministic, in-loop LLM client cleanup.

    Provider SDKs close their HTTP transports from ``__del__`` on whatever loop
    is running at GC time, which fails with "Event loop is closed" when the
    connections belong to an earlier loop. AnkaLoop therefore closes every
    client on the loop that served it; these tests pin that contract.
    """

    def test_aclose_closes_underlying_sdk_client(self):
        closed = []

        class FakeSDKClient:
            async def close(self):
                closed.append(True)

        provider = SimpleNamespace(client=FakeSDKClient())
        with patch("any_llm.AnyLLM.create", return_value=provider):
            client = AnyLLMClient("gmi", None, "key", "model")

        asyncio.run(client.aclose())

        assert closed == [True]

    def test_aclose_prefers_provider_level_close(self):
        closed = []

        class FakeProvider:
            client = SimpleNamespace()

            async def aclose(self):
                closed.append(True)

        with patch("any_llm.AnyLLM.create", return_value=FakeProvider()):
            client = AnyLLMClient("gmi", None, "key", "model")

        asyncio.run(client.aclose())

        assert closed == [True]

    def test_aclose_suppresses_close_failures(self):
        class FailingSDKClient:
            async def close(self):
                raise RuntimeError("Event loop is closed")

        provider = SimpleNamespace(client=FailingSDKClient())
        with patch("any_llm.AnyLLM.create", return_value=provider):
            client = AnyLLMClient("gmi", None, "key", "model")

        # A failing close must never mask the outcome the client already served.
        asyncio.run(client.aclose())

    def test_responses_client_aclose_closes_underlying_sdk_client(self):
        closed = []

        class FakeSDKClient:
            async def close(self):
                closed.append(True)

        provider = SimpleNamespace(client=FakeSDKClient())
        with patch("any_llm.AnyLLM.create", return_value=provider):
            client = OpenAIResponsesClient("https://api.openai.com/v1", "key", "model")

        asyncio.run(client.aclose())

        assert closed == [True]


class TestOverflowClassificationAndPromptCacheControls:
    """Tests for provider overflow detection, clamping, unknown-model preflight, and caching."""

    @pytest.mark.parametrize(
        ("message", "status", "expected_window"),
        [
            ("prompt is too long: 215000 tokens > 200000 maximum", 400, 200_000),
            ("This model's maximum context length is 131072 tokens.", 400, 131_072),
            ("input token count (150000) exceeds the maximum number of tokens allowed (128000)", 400, 128_000),
            ("context_length_exceeded: request exceeds the context window", 400, None),
            ("Request Entity Too Large", 413, None),
        ],
    )
    def test_classify_provider_error_recognizes_context_overflow(self, message, status, expected_window):
        from ankaloop.llm import classify_provider_error

        class FakeProviderExc(Exception):
            def __init__(self, msg, code):
                super().__init__(msg)
                self.status_code = code

        err = classify_provider_error(FakeProviderExc(message, status))
        assert isinstance(err, ContextOverflowError)
        assert err.kind == ProviderErrorKind.CONTEXT_OVERFLOW
        assert err.from_provider is True
        assert err.reported_context_window == expected_window

    def test_rate_limit_tpm_is_not_misclassified_as_overflow(self):
        from ankaloop.llm import classify_provider_error

        class FakeRateLimitExc(Exception):
            status_code = 400

        err = classify_provider_error(
            FakeRateLimitExc("Rate limit reached: tokens per minute (TPM) exceeded for model")
        )
        assert not isinstance(err, ContextOverflowError)
        assert err.kind == ProviderErrorKind.RATE_LIMIT

    def test_silent_context_overflow_detection(self):
        from ankaloop.llm import LLMResponse, TokenUsage, is_silent_context_overflow

        resp_over = LLMResponse(
            content="ok",
            stop_reason="stop",
            usage=TokenUsage(input_tokens=130_000, output_tokens=5, total_tokens=130_005),
        )
        assert is_silent_context_overflow(resp_over, 128_000, authoritative_window=True) is True
        assert is_silent_context_overflow(resp_over, 128_000, authoritative_window=False) is False

        resp_empty_len = LLMResponse(
            content=None,
            stop_reason="length",
            usage=TokenUsage(input_tokens=125_000, output_tokens=0, total_tokens=125_000),
        )
        assert is_silent_context_overflow(resp_empty_len, 128_000, authoritative_window=False) is True

    def test_unknown_gateway_model_is_not_blocked_by_local_preflight(self):
        with (
            patch("ankaloop.models_db.load_models_cache", return_value=None),
            patch("any_llm.AnyLLM.create") as mock_create,
        ):
            captured: dict = {}

            def fake_completion(**kwargs):
                captured.update(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")
                    ],
                    usage=None,
                )

            mock_create.return_value = SimpleNamespace(completion=fake_completion)
            client = OpenAIClient(
                base_url="https://gateway.internal/v1",
                api_key="test-key",
                model="corp-gw/brand-new-model-v9",
            )
            # >200K estimated tokens should NOT be blocked locally for an unknown model.
            resp = client.chat([{"role": "user", "content": "word " * 250_000}])
            assert resp.content == "ok"
            assert captured["model"] == "corp-gw/brand-new-model-v9"

    def test_auto_output_limit_is_clamped_to_remaining_context(self):
        with patch("any_llm.AnyLLM.create") as mock_create:
            captured: dict = {}

            def fake_completion(**kwargs):
                captured.update(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")
                    ],
                    usage=None,
                )

            mock_create.return_value = SimpleNamespace(completion=fake_completion)
            client = OpenAIClient(
                base_url="https://api.openai.com/v1",
                api_key="test-key",
                model="clamped-model",
                model_config=ModelConfig(model_id="clamped-model", context_window=20_000, output_limit=16_000),
            )
            # ~10K tokens input + 16K default output would have overflowed before clamping;
            # clamping shrinks max_tokens to fit instead of failing preflight.
            resp = client.chat([{"role": "user", "content": "token " * 7_000}])
            assert resp.content == "ok"
            assert 256 <= captured["max_tokens"] < 16_000

    def test_anthropic_prompt_cache_breakpoints_and_opt_out(self):
        with patch("any_llm.AnyLLM.create") as mock_create:
            calls: list[dict] = []

            def fake_completion(**kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")
                    ],
                    usage=None,
                )

            mock_create.return_value = SimpleNamespace(completion=fake_completion)
            client = AnthropicClient(
                api_key="test-key",
                model="claude-sonnet-5-5",
                prompt_cache="long",
            )
            msgs = [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
            ]
            client.chat(msgs, prompt_cache_key="session-123")
            assert len(calls) == 1
            sent = calls[0]["messages"]
            # Original caller messages are never mutated.
            assert isinstance(msgs[0]["content"], str)
            assert sent[0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
            assert sent[1]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
            # Anthropic never receives OpenAI-only prompt_cache_key.
            assert "prompt_cache_key" not in calls[0]

            # cache_retention="none" disables breakpoints for one-off summarization calls.
            client.chat(msgs, cache_retention="none")
            assert calls[1]["messages"][0]["content"] == "You are helpful."
            assert calls[1]["messages"][1]["content"] == "Hello"

    def test_openai_prompt_cache_key_routing_and_gateway_safety(self):
        with patch("any_llm.AnyLLM.create") as mock_create:
            calls: list[dict] = []

            def fake_completion(**kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")
                    ],
                    usage=None,
                )

            mock_create.return_value = SimpleNamespace(completion=fake_completion)
            official = OpenAIClient(
                base_url="https://api.openai.com/v1",
                api_key="test-key",
                model="gpt-5.5",
            )
            official.chat([{"role": "user", "content": "hi"}], prompt_cache_key="s" * 80)
            assert calls[-1]["prompt_cache_key"] == "s" * 64

            # Custom gateway in "auto" mode does NOT get unknown prompt_cache_key field.
            gateway = OpenAIClient(
                base_url="https://custom-gateway.internal/v1",
                api_key="test-key",
                model="gw/model",
            )
            gateway.chat([{"role": "user", "content": "hi"}], prompt_cache_key="sess-1")
            assert "prompt_cache_key" not in calls[-1]

            # Explicit prompt_cache="short" opts a custom gateway in.
            gateway_opt_in = OpenAIClient(
                base_url="https://custom-gateway.internal/v1",
                api_key="test-key",
                model="gw/model",
                prompt_cache="short",
            )
            gateway_opt_in.chat([{"role": "user", "content": "hi"}], prompt_cache_key="sess-1")
            assert calls[-1]["prompt_cache_key"] == "sess-1"

    def test_resolve_model_limits_preserves_gateway_discovered_window(self):
        """BaseLLMClient must pass base_url so gateway /models windows are not clobbered by default 200K."""
        from ankaloop.compaction import (
            clear_gateway_model_metadata,
            register_gateway_model_metadata,
        )

        clear_gateway_model_metadata()
        try:
            register_gateway_model_metadata(
                "https://gw.example.com/v1",
                "group/beam-all",
                context_window=1_000_000,
                output_limit=128_000,
            )
            with (
                patch("ankaloop.models_db.load_models_cache", return_value=None),
                patch("any_llm.AnyLLM.create", return_value=SimpleNamespace()),
            ):
                client = OpenAIClient(
                    base_url="https://gw.example.com/v1",
                    api_key="test-key",
                    model="group/beam-all",
                )
                window, output_limit, authoritative = client._resolve_model_limits("group/beam-all")
                assert window == 1_000_000
                assert output_limit == 128_000
                assert authoritative is True
        finally:
            clear_gateway_model_metadata()
