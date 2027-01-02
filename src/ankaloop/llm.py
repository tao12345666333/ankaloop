"""Unified LLM client abstraction built on any-llm."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, cast

import httpx

from .auth import ApiKeyCommandError, format_auth_header, resolve_api_key_command
from .compaction import (
    DEFAULT_OUTPUT_LIMIT,
    estimate_request_tokens,
    get_model_context_window,
    get_model_output_limit,
    resolve_model_context_window,
    resolve_model_output_limit,
)
from .config import ChatConfig, ModelConfig
from .content import (
    anthropic_tool_content,
    content_images,
    content_text,
    downgrade_images_for_model,
    image_data_url,
    is_image_block,
    messages_have_images,
    openai_content_parts,
)
from .user_agent import default_headers

logger = logging.getLogger(__name__)

# Type aliases for commonly used complex types
ToolCall = dict[str, Any]
Message = dict[str, Any]


class ProviderErrorKind(StrEnum):
    """Stable categories for failures returned by model providers."""

    AUTH = "auth"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    SERVER = "server"
    INVALID_REQUEST = "invalid_request"
    CONTEXT_OVERFLOW = "context_overflow"
    PROTOCOL = "protocol"
    INCOMPLETE_STREAM = "incomplete_stream"
    UNKNOWN = "unknown"


class ProviderError(RuntimeError):
    """A safe, structured provider failure suitable for transport responses."""

    def __init__(
        self,
        kind: ProviderErrorKind,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
        retryable: bool = False,
        partial_output: bool = False,
    ):
        self.kind = kind
        self.status_code = status_code
        self.retry_after = retry_after
        self.retryable = retryable
        self.partial_output = partial_output
        status = f" (HTTP {status_code})" if status_code is not None else ""
        messages = {
            ProviderErrorKind.AUTH: "Model provider authentication failed",
            ProviderErrorKind.RATE_LIMIT: "Model provider rate limit was exceeded",
            ProviderErrorKind.TIMEOUT: "Model provider request timed out",
            ProviderErrorKind.CONNECTION: "Could not connect to the model provider",
            ProviderErrorKind.SERVER: "Model provider is temporarily unavailable",
            ProviderErrorKind.INVALID_REQUEST: "Model provider rejected the request",
            ProviderErrorKind.CONTEXT_OVERFLOW: "Model request exceeds the configured context window",
            ProviderErrorKind.PROTOCOL: "Model provider returned an invalid response",
            ProviderErrorKind.INCOMPLETE_STREAM: "Model provider stream ended before completion",
            ProviderErrorKind.UNKNOWN: "Model provider request failed",
        }
        super().__init__(messages[kind] + status)


class IncompleteStreamError(ProviderError):
    """The provider stream ended without a finish reason (dropped or aborted).

    Raised when a streaming response terminates without ever carrying a
    ``finish_reason``; whatever partial text already arrived must not be
    treated as the complete answer. Retryable while nothing was emitted —
    the caller clears that flag once partial output reached the user.
    """

    def __init__(self) -> None:
        super().__init__(ProviderErrorKind.INCOMPLETE_STREAM, retryable=True)


class ContextOverflowError(ProviderError):
    """A non-retryable failure when a request exceeds the model's context window.

    May be raised locally by preflight validation (for authoritative windows) or
    synthesized by :func:`classify_provider_error` when an upstream provider or
    gateway rejects the request for exceeding its context limit.
    """

    def __init__(
        self,
        *,
        input_tokens: int = 0,
        input_limit: int = 0,
        context_window: int = 0,
        output_reserve: int = 0,
        status_code: int | None = None,
        from_provider: bool = False,
        reported_context_window: int | None = None,
    ):
        self.input_tokens = input_tokens
        self.input_limit = input_limit
        self.context_window = context_window
        self.output_reserve = output_reserve
        self.from_provider = from_provider
        self.reported_context_window = reported_context_window
        self.timeline_emitted = False
        super().__init__(ProviderErrorKind.CONTEXT_OVERFLOW, status_code=status_code)


# Provider/gateway context-overflow error patterns (inspired by Pi's overflow.ts).
# Checked before generic HTTP 4xx -> INVALID_REQUEST so unknown/gateway models
# enter the overflow -> calibrate -> compact -> retry recovery path.
_OVERFLOW_ERROR_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"prompt is too long",
        r"input is too long for requested model",
        r"exceeds the context window",
        r"input token count\s*(?:\(\d[\d,]*\))?\s*exceeds the maximum",
        r"maximum prompt length is \d+",
        r"reduce the length of the (?:messages|prompt|completion)",
        r"maximum context length is \d+",
        r"context_length_exceeded",
        r"model_context_window_exceeded",
        r"exceeds the limit of \d+",
        r"exceeds the available context size",
        r"greater than the context length",
        r"context window exceeds limit",
        r"exceeded model token limit",
        r"too large for model with \d+ maximum context length",
        r"context length.*exceeded",
        r"context window.*(?:exceeded|limit)",
        r"exceeds.*(?:max|maximum).*(?:context|token|input)\s*(?:length|limit|size|tokens)",
        r"(?:prompt|input|request|total)\s+tokens?.*exceed",
        r"request too large.*tokens",
        r"tokens?\s+exceed(?:s|ed)?\s+(?:the\s+)?(?:max|maximum|model)",
        r"too many tokens",
        r"request entity too large",
        r"payload too large",
    )
)

# Rate-limit / billing errors that sometimes mention "tokens" (e.g. TPM limits)
# and must NOT be misclassified as context window overflow.
_NON_OVERFLOW_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"rate\s*limit",
        r"tokens?\s+per\s+minute",
        r"\btpm\b",
        r"\brpm\b",
        r"too many requests",
        r"quota\s+exceeded",
        r"insufficient\s+(?:credits|balance|quota)",
        r"spend\s+limit",
        r"billing",
    )
)

_REPORTED_WINDOW_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"maximum context length is (\d[\d,]*)",
        r"max(?:imum)?\s+(?:context|prompt)\s+(?:length|size|window)\s*(?:is|of|:)\s*(\d[\d,]*)",
        r"model with (\d[\d,]*)\s+maximum context",
        r">\s*(\d[\d,]*)\s*(?:maximum|max|limit|tokens)",
        r"exceeds the (?:maximum\s+(?:number of\s+)?tokens\s+allowed\s*\(|limit of )(\d[\d,]*)",
        r"context window\s*(?:is|of|:)?\s*(\d[\d,]*)\s*tokens",
    )
)

_SILENT_OVERFLOW_STOP_REASONS = frozenset(
    {"length", "max_tokens", "max_output_tokens", "incomplete", "model_context_window_exceeded"}
)


def is_context_overflow_error(text: str, status_code: int | None = None) -> bool:
    """Return True when a provider error message/status indicates context overflow."""
    if status_code == 429:
        return False
    if text and any(p.search(text) for p in _NON_OVERFLOW_PATTERNS):
        return False
    if status_code == 413:
        return True
    if not text:
        return False
    return any(p.search(text) for p in _OVERFLOW_ERROR_PATTERNS)


def extract_context_window_from_error(text: str) -> int | None:
    """Extract a provider-reported context limit (in tokens) from an error string."""
    if not text:
        return None
    for pattern in _REPORTED_WINDOW_PATTERNS:
        match = pattern.search(text)
        if match:
            try:
                value = int(match.group(1).replace(",", ""))
                if 1024 <= value <= 10_000_000:
                    return value
            except ValueError:
                continue
    return None


def is_silent_context_overflow(
    response: LLMResponse,
    context_window: int,
    *,
    authoritative_window: bool = False,
) -> bool:
    """Detect providers that signal context overflow inside a 200 OK response."""
    usage = getattr(response, "usage", None)
    if usage is None or context_window <= 0:
        return False
    if authoritative_window and usage.prompt_tokens > context_window:
        return True
    stop_reason = (getattr(response, "stop_reason", None) or "").strip().lower()
    return (
        stop_reason in _SILENT_OVERFLOW_STOP_REASONS
        and not response.content
        and not response.tool_calls
        and usage.output_tokens == 0
        and usage.prompt_tokens >= int(context_window * 0.95)
    )


def clamp_max_tokens_to_context(
    requested_output: int,
    estimated_input: int,
    context_window: int,
) -> int:
    """Shrink an automatically-chosen ``max_tokens`` to fit the remaining window.

    Prevents large default output caps (e.g. 32K/64K) from causing avoidable
    ``input + max_tokens > context_window`` rejections when the prompt itself
    still fits inside ``context_window``.
    """
    if context_window <= 0 or requested_output <= 0:
        return requested_output
    safety = 0 if context_window <= 4096 else min(4096, max(1024, int(estimated_input * 0.15)))
    remaining = context_window - estimated_input - safety
    if remaining <= 0:
        return requested_output
    floor = 1 if context_window <= 4096 else min(256, requested_output)
    return min(requested_output, max(floor, remaining))


PROMPT_CACHE_POLICIES = frozenset({"auto", "off", "short", "long"})


def normalize_prompt_cache_policy(value: str | None) -> str:
    """Normalize a configured prompt cache policy string."""
    if value is None:
        return "auto"
    policy = str(value).strip().lower()
    if not policy:
        return "auto"
    if policy not in PROMPT_CACHE_POLICIES:
        allowed = ", ".join(sorted(PROMPT_CACHE_POLICIES))
        raise ValueError(f"Unsupported prompt_cache {value!r}; expected one of: {allowed}")
    return policy


def _attach_cache_control(message: Message, cache_control: dict[str, str]) -> Message | None:
    """Return a copy of ``message`` with ``cache_control`` on its trailing text block."""
    content = message.get("content")
    if isinstance(content, str):
        if not content:
            return None
        updated = dict(message)
        updated["content"] = [{"type": "text", "text": content, "cache_control": dict(cache_control)}]
        return updated
    if isinstance(content, list) and content:
        blocks = [dict(block) if isinstance(block, dict) else block for block in content]
        for idx in range(len(blocks) - 1, -1, -1):
            block = blocks[idx]
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                block["cache_control"] = dict(cache_control)
                updated = dict(message)
                updated["content"] = blocks
                return updated
    return None


def _apply_anthropic_cache_breakpoints(
    messages: list[Message],
    *,
    ttl: str | None = None,
    include_tool_messages: bool = True,
) -> list[Message]:
    """Return a copy of ``messages`` with Anthropic prompt-cache breakpoints.

    Marks two breakpoints (well within Anthropic's 4-breakpoint cap):
    1. The trailing ``system`` message (static system prompt prefix).
    2. The trailing ``user`` (or ``tool`` when supported) message (rolling
       conversation prefix across turns and multi-step tool loops).
    """
    if not messages:
        return messages
    cc: dict[str, str] = {"type": "ephemeral"}
    if ttl == "1h":
        cc["ttl"] = "1h"

    result = list(messages)
    # Breakpoint 1: last system message.
    for idx in range(len(result) - 1, -1, -1):
        if result[idx].get("role") == "system":
            patched = _attach_cache_control(result[idx], cc)
            if patched is not None:
                result[idx] = patched
            break

    # Breakpoint 2: rolling breakpoint on the last user (or tool) message.
    eligible_roles = {"user", "tool"} if include_tool_messages else {"user"}
    for idx in range(len(result) - 1, -1, -1):
        if result[idx].get("role") in eligible_roles:
            patched = _attach_cache_control(result[idx], cc)
            if patched is not None:
                result[idx] = patched
                break

    return result


def _provider_status_code(error: BaseException) -> int | None:
    """Extract an HTTP status code from common provider SDK exception shapes."""
    direct = getattr(error, "status_code", None)
    response = getattr(error, "response", None)
    value = direct if direct is not None else getattr(response, "status_code", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _provider_retry_after(error: BaseException) -> float | None:
    """Extract a numeric Retry-After value when exposed by an SDK response."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = headers.get("retry-after") or headers.get("Retry-After")
    try:
        return max(0.0, float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


def classify_provider_error(error: BaseException, *, partial_output: bool = False) -> ProviderError:
    """Classify an arbitrary provider SDK exception without exposing its message."""
    if isinstance(error, ProviderError):
        if partial_output and not error.partial_output:
            error.partial_output = True
            error.retryable = False
        return error

    chain: list[BaseException] = []
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(chain) < 8:
        seen.add(id(current))
        chain.append(current)
        nested = getattr(current, "original_exception", None)
        current = nested if isinstance(nested, BaseException) else current.__cause__

    status = next((code for item in chain if (code := _provider_status_code(item)) is not None), None)
    names = " ".join(type(item).__name__.lower() for item in chain)
    text = " ".join(str(item).lower() for item in chain)
    if status in {401, 403} or "authentication" in names or "permissiondenied" in names:
        kind = ProviderErrorKind.AUTH
    elif status == 429 or "ratelimit" in names or "rate limit" in text:
        kind = ProviderErrorKind.RATE_LIMIT
    elif is_context_overflow_error(text, status_code=status):
        reported = extract_context_window_from_error(text)
        return ContextOverflowError(
            input_tokens=0,
            input_limit=0,
            context_window=reported or 0,
            output_reserve=0,
            status_code=status,
            from_provider=True,
            reported_context_window=reported,
        )
    elif any(isinstance(item, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)) for item in chain) or (
        "timeout" in names
    ):
        kind = ProviderErrorKind.TIMEOUT
    elif any(isinstance(item, (ConnectionError, httpx.NetworkError)) for item in chain) or any(
        marker in names for marker in ("connection", "connecterror", "networkerror")
    ):
        kind = ProviderErrorKind.CONNECTION
    elif status is not None and status >= 500:
        kind = ProviderErrorKind.SERVER
    elif status is not None and 400 <= status < 500:
        kind = ProviderErrorKind.INVALID_REQUEST
    elif any(isinstance(item, (ValueError, TypeError)) for item in chain):
        kind = ProviderErrorKind.PROTOCOL
    else:
        kind = ProviderErrorKind.UNKNOWN

    retryable = kind in {
        ProviderErrorKind.RATE_LIMIT,
        ProviderErrorKind.TIMEOUT,
        ProviderErrorKind.CONNECTION,
        ProviderErrorKind.SERVER,
    }
    return ProviderError(
        kind,
        status_code=status,
        retry_after=next(
            (value for item in chain if (value := _provider_retry_after(item)) is not None),
            None,
        ),
        retryable=retryable and not partial_output,
        partial_output=partial_output,
    )


def _extract_think_tags(content: str) -> tuple[str | None, str]:
    """Extract content from <think> tags and return (thinking, remaining_content)."""
    pattern = r"<think>(.*?)</think>"
    matches = re.findall(pattern, content, re.DOTALL)
    if matches:
        thinking = "\n".join(m.strip() for m in matches)
        remaining = re.sub(pattern, "", content, flags=re.DOTALL).strip()
        return thinking, remaining
    return None, content


class _ThinkTagStreamSplitter:
    """Incrementally split streamed content into visible text and <think> reasoning.

    Providers that embed reasoning as ``<think>`` tags inside the content stream
    need tag-aware routing: visible text goes to the content callback and the
    tag bodies go to the reasoning callback. Tag fragments may straddle chunk
    boundaries, so a trailing partial tag is held back until it resolves.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, delta: str) -> tuple[str, str]:
        """Consume one chunk and return the (content, reasoning) safe to emit."""
        self._buf += delta
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        while self._buf:
            tag = self._CLOSE if self._in_think else self._OPEN
            index = self._buf.find(tag)
            if index == -1:
                hold = self._partial_tag_suffix(self._buf, tag)
                emit = self._buf[: len(self._buf) - hold]
                self._buf = self._buf[len(self._buf) - hold :]
                (reasoning_parts if self._in_think else content_parts).append(emit)
                break
            (reasoning_parts if self._in_think else content_parts).append(self._buf[:index])
            self._buf = self._buf[index + len(tag) :]
            self._in_think = not self._in_think
        return "".join(content_parts), "".join(reasoning_parts)

    def flush(self) -> tuple[str, str]:
        """Emit whatever remains once the stream ends."""
        buf, self._buf = self._buf, ""
        return ("", buf) if self._in_think else (buf, "")

    @staticmethod
    def _partial_tag_suffix(text: str, tag: str) -> int:
        """Length of the longest text suffix that could still grow into tag."""
        for size in range(min(len(text), len(tag) - 1), 0, -1):
            if text.endswith(tag[:size]):
                return size
        return 0


def _response_field(value: Any, name: str, default: Any = None) -> Any:
    """Read a field from SDK objects or dictionaries."""
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _largest_output_limit(values: tuple[Any, ...]) -> int | None:
    """Return the largest explicitly requested output-token limit."""
    limits = [max(0, int(value)) for value in values if value is not None]
    return max(limits) if limits else None


def _first_chat_choice(response: Any) -> Any:
    """Return the first chat-completions choice or raise a clear provider error."""
    choices = _response_field(response, "choices")
    if not choices:
        raise ValueError(
            "Provider returned a chat completion response without choices. "
            "Check that api_type, base_url, and model match the provider's supported API."
        )
    return choices[0]


def _split_response_content(
    content: str | None,
    reasoning_content: str | None,
    *,
    allow_reasoning_as_content: bool,
) -> tuple[str | None, str | None]:
    """Split provider content into user-visible content and hidden thinking."""
    thinking_from_content = None
    if content:
        thinking_from_content, content = _extract_think_tags(content)

    if reasoning_content and not content and allow_reasoning_as_content:
        return thinking_from_content, reasoning_content

    if reasoning_content:
        if thinking_from_content:
            reasoning_content = "\n".join([reasoning_content, thinking_from_content])
        return reasoning_content, content

    return thinking_from_content, content


def _reasoning_content(value: Any) -> str | None:
    """Read normalized any-llm reasoning, with legacy provider fallback."""
    reasoning = _response_field(value, "reasoning")
    if isinstance(reasoning, str):
        return reasoning
    if reasoning is not None:
        content = _response_field(reasoning, "content")
        if content:
            return str(content)
    legacy = _response_field(value, "reasoning_content")
    return str(legacy) if legacy else None


def _extra_content(value: Any) -> dict[str, Any] | None:
    """Extract provider extra_content (e.g., Gemini thought_signature) if present."""
    extra = _response_field(value, "extra_content")
    if isinstance(extra, dict) and extra:
        return extra
    return None


@dataclass
class TokenUsage:
    """Normalized token usage returned by an LLM provider."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_input_tokens: int = 0

    @property
    def prompt_tokens(self) -> int:
        """Return all tokens occupying the input context."""
        return self.input_tokens + self.cached_input_tokens + self.cache_write_input_tokens


@dataclass
class LLMResponse:
    """Unified response from LLM."""

    content: str | None
    tool_calls: list[ToolCall] | None = None
    stop_reason: str | None = None
    thinking: str | None = None  # Reasoning/thinking content from LLM
    usage: TokenUsage | None = None


# Reasoning effort levels accepted by any-llm and forwarded to providers.
REASONING_EFFORT_LEVELS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max", "auto"})


def normalize_reasoning_effort(value: str | None) -> str | None:
    """Normalize a configured reasoning effort level.

    Returns ``None`` for unset values and ``"auto"`` (the provider default: send
    nothing). Raises ``ValueError`` for unsupported levels so configuration
    mistakes surface at startup instead of at request time.
    """
    if value is None:
        return None
    level = str(value).strip().lower()
    if not level or level == "auto":
        return None
    if level not in REASONING_EFFORT_LEVELS:
        allowed = ", ".join(sorted(REASONING_EFFORT_LEVELS))
        raise ValueError(f"Unsupported reasoning_effort {value!r}; expected one of: {allowed}")
    return level


def _usage_value(usage: Any, name: str) -> int:
    """Read an integer usage field from SDK objects or dictionaries."""
    if usage is None:
        return 0
    value = usage.get(name, 0) if isinstance(usage, dict) else getattr(usage, name, 0)
    return int(value or 0)


def _usage_details_value(usage: Any, details_name: str, value_name: str) -> int:
    """Read a nested usage detail from SDK objects or dictionaries."""
    if usage is None:
        return 0
    details = usage.get(details_name) if isinstance(usage, dict) else getattr(usage, details_name, None)
    return _usage_value(details, value_name)


def _openai_chat_usage(usage: Any) -> TokenUsage | None:
    """Normalize Chat Completions usage."""
    if usage is None:
        return None
    prompt_tokens = _usage_value(usage, "prompt_tokens")
    output_tokens = _usage_value(usage, "completion_tokens")
    cache_read = _usage_details_value(usage, "prompt_tokens_details", "cached_tokens")
    cache_write = _usage_details_value(usage, "prompt_tokens_details", "cache_write_tokens")
    input_tokens = max(0, prompt_tokens - cache_read - cache_write)
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=_usage_value(usage, "total_tokens") or prompt_tokens + output_tokens,
        cached_input_tokens=cache_read,
        cache_write_input_tokens=cache_write,
    )


def _responses_usage(usage: Any) -> TokenUsage | None:
    """Normalize OpenAI Responses API usage."""
    if usage is None:
        return None
    provider_input_tokens = _usage_value(usage, "input_tokens")
    output_tokens = _usage_value(usage, "output_tokens")
    cache_read = _usage_details_value(usage, "input_tokens_details", "cached_tokens")
    input_tokens = max(0, provider_input_tokens - cache_read)
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=_usage_value(usage, "total_tokens") or provider_input_tokens + output_tokens,
        cached_input_tokens=cache_read,
    )


# Models already flagged for a missing output limit, so the warning fires once
# per model/provider pair per process instead of on every request.
_unknown_output_limit_warned: set[tuple[str, str | None]] = set()


def _warn_unknown_output_limit(model: str, provider_id: str | None = None) -> None:
    """Warn once per model that no output-token limit is known.

    The remediation differs by provider: most APIs accept a request without a
    cap (the provider default applies), but Anthropic requires ``max_tokens``,
    so requests there carry the ``DEFAULT_OUTPUT_LIMIT`` fallback instead.
    """
    key = (model, provider_id)
    if key in _unknown_output_limit_warned:
        return
    _unknown_output_limit_warned.add(key)
    if provider_id == "anthropic":
        logger.warning(
            "No output-token limit is known for model '%s'; Anthropic requires max_tokens, "
            "so requests will carry the fallback of %d tokens. Set output_limit in the model's "
            "config ([chat.model_config] or the provider profile) to choose a bound.",
            model,
            DEFAULT_OUTPUT_LIMIT,
        )
    else:
        logger.warning(
            "No output-token limit is known for model '%s'; requests will omit max_tokens "
            "and the provider's own default applies. Set output_limit in the model's config "
            "([chat.model_config] or the provider profile) to choose a bound.",
            model,
        )


def _prepare_chat_completion_messages(
    messages: list[Message],
    *,
    supports_images: bool,
    anthropic_tools: bool = False,
) -> list[Message]:
    """Convert canonical content blocks for OpenAI-style chat completions.

    * user content lists become OpenAI content parts (text + ``image_url``);
      any-llm's Anthropic provider converts those to Anthropic image blocks;
    * tool results stay text-only for most providers, and their images follow
      in one user message after the consecutive tool results (pi's
      ``openai-completions`` pattern, since OpenAI rejects images inside a
      tool message). Anthropic accepts images inside ``tool_result`` content,
      so for that provider they stay in the tool message in Anthropic shape;
    * images are downgraded to placeholders first when the model does not
      declare image input.
    """
    if not any(isinstance(message.get("content"), list) for message in messages):
        return list(messages)
    prepared = downgrade_images_for_model(messages, supports_images)
    out: list[Message] = []
    pending_images: list[dict[str, Any]] = []

    def flush_tool_images() -> None:
        nonlocal pending_images
        if pending_images:
            out.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Attached image(s) from tool result:"},
                        *pending_images,
                    ],
                }
            )
        pending_images = []

    for message in prepared:
        role = message.get("role")
        content = message.get("content")
        if role == "tool" and isinstance(content, list):
            if anthropic_tools:
                copied = dict(message)
                copied["content"] = anthropic_tool_content(content)
                out.append(copied)
                continue
            images = content_images(content)
            text = content_text(content) or ("(see attached image)" if images else "(no tool output)")
            tool_message = {key: value for key, value in message.items() if key != "content"}
            tool_message["content"] = text
            out.append(tool_message)
            pending_images.extend(
                {"type": "image_url", "image_url": {"url": image_data_url(block)}} for block in images
            )
            continue
        if pending_images:
            flush_tool_images()
        if role == "user" and isinstance(content, list):
            converted = openai_content_parts(content)
            if isinstance(converted, list) and not converted:
                continue
            copied = dict(message)
            copied["content"] = converted
            out.append(copied)
            continue
        out.append(message)
    flush_tool_images()
    return out


def _responses_input_items(
    messages: list[Message],
    *,
    supports_images: bool,
) -> list[Message]:
    """Convert canonical messages into OpenAI Responses API input items."""
    prepared = downgrade_images_for_model(messages, supports_images)
    converted: list[Message] = []
    pending_images: list[dict[str, Any]] = []

    def flush_tool_images() -> None:
        nonlocal pending_images
        if pending_images:
            converted.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Attached image(s) from tool result:"},
                        *pending_images,
                    ],
                }
            )
        pending_images = []

    for message in prepared:
        role = message.get("role")
        content = message.get("content")
        if role == "tool":
            images = content_images(content) if isinstance(content, list) else []
            text = content_text(content) or ("(see attached image)" if images else "(no tool output)")
            converted.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id"),
                    "output": text,
                }
            )
            pending_images.extend({"type": "input_image", "image_url": image_data_url(block)} for block in images)
            continue
        if pending_images:
            flush_tool_images()
        if role == "assistant" and message.get("tool_calls"):
            if message.get("content"):
                converted.append({"role": "assistant", "content": content_text(message["content"])})
            for tool_call in message["tool_calls"]:
                function = tool_call.get("function", {})
                converted.append(
                    {
                        "type": "function_call",
                        "call_id": tool_call.get("id"),
                        "name": function.get("name"),
                        "arguments": function.get("arguments", "{}"),
                    }
                )
            continue
        if role == "user" and isinstance(content, list):
            items: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and block.get("text"):
                    items.append({"type": "input_text", "text": block["text"]})
                elif is_image_block(block):
                    items.append({"type": "input_image", "image_url": image_data_url(block)})
            converted.append({"role": "user", "content": items})
            continue
        converted.append(
            {
                "role": role,
                "content": content if isinstance(content, str) else content_text(content),
            }
        )
    flush_tool_images()
    return converted


class BaseLLMClient(ABC):
    """Base class for LLM clients."""

    model: str  # Model name/identifier
    # Underlying SDK client; its TIMEOUT_SUPPORT attribute gates timeout forwarding.
    client: Any
    # Configured per-request timeout, forwarded to non-streaming calls on
    # providers with native timeout support (see _nonstreaming_request_timeout).
    _request_timeout: float | None
    reasoning_effort: str | None = None  # class-level default; __init__ normalizes configured values
    reasoning_as_content: bool = False  # class-level default; __init__ stores configured value

    def _configure_request_limits(
        self,
        *,
        model_config: ModelConfig | None = None,
        provider_id: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        extra_headers: dict[str, str] | None = None,
        prompt_cache: str | None = None,
    ) -> None:
        """Configure model metadata used by the request-size guard and cache policy."""
        self._model_config = model_config
        self._provider_id = provider_id
        self._base_url = base_url
        self._api_key = api_key
        self._extra_headers = dict(extra_headers) if extra_headers else None
        self._prompt_cache = normalize_prompt_cache_policy(prompt_cache)
        self._request_limit_cache: dict[str, tuple[int, int, bool]] = {}
        self._supports_images_cache: dict[tuple[str, str | None, bool | None], bool] = {}
        self._context_overflow_callback: Any | None = None

    def invalidate_request_limit_cache(self) -> None:
        """Clear cached model window/output limits (e.g. after runtime calibration)."""
        cache = getattr(self, "_request_limit_cache", None)
        if isinstance(cache, dict):
            cache.clear()
        image_cache = getattr(self, "_supports_images_cache", None)
        if isinstance(image_cache, dict):
            image_cache.clear()

    def _resolve_model_limits(self, model: str) -> tuple[int, int, bool]:
        """Resolve ``(context_window, configured_output, is_authoritative)`` for ``model``."""
        model_config = getattr(self, "_model_config", None)
        configured_model = getattr(self, "model", None)
        model_config_id = getattr(model_config, "model_id", None)
        if (model_config_id and model_config_id != model) or (model != configured_model and model_config_id != model):
            model_config = None
        provider_id = getattr(self, "_provider_id", None)
        base_url = getattr(self, "_base_url", None)
        limit_cache = getattr(self, "_request_limit_cache", {})
        limits = limit_cache.get(model)
        if limits is None:
            resolution = resolve_model_context_window(
                model,
                provider_id=provider_id,
                model_config=model_config,
                base_url=base_url,
            )
            window = get_model_context_window(
                model,
                provider_id=provider_id,
                model_config=model_config,
                base_url=base_url,
            )
            # If get_model_context_window was patched (e.g. in tests) or returned
            # a value distinct from resolution, treat it as authoritative.
            authoritative = resolution.is_authoritative or (window != resolution.window)
            effective_window = window if window != resolution.window else resolution.window
            configured_output = get_model_output_limit(
                model,
                provider_id=provider_id,
                model_config=model_config,
                base_url=base_url,
            )
            limits = (effective_window, configured_output, authoritative)
            limit_cache[model] = limits
            self._request_limit_cache = limit_cache
        return limits

    def _supports_images(self, model: str) -> bool:
        """Whether the active model may receive image content blocks."""
        model_config = getattr(self, "_model_config", None)
        configured_model = getattr(self, "model", None)
        model_config_id = getattr(model_config, "model_id", None)
        if (model_config_id and model_config_id != model) or (model != configured_model and model_config_id != model):
            model_config = None
        provider_id = getattr(self, "_provider_id", None)
        explicit = getattr(model_config, "supports_images", None) if model_config is not None else None
        cache = getattr(self, "_supports_images_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._supports_images_cache = cache
        key = (model, provider_id, explicit)
        if key not in cache:
            from .models_db import resolve_model_supports_images

            cache[key] = resolve_model_supports_images(
                model,
                provider_id=provider_id,
                model_config=model_config,
            )
        return bool(cache[key])

    def _clamp_auto_output_limit(
        self,
        default_output: int | None,
        messages: list[Message],
        tools: list[Message] | None,
        *,
        model: str,
    ) -> int | None:
        """Clamp an automatically selected output cap so it fits the remaining window."""
        if default_output is None:
            return None
        context_window, _configured_output, authoritative = self._resolve_model_limits(model)
        if not authoritative or context_window <= 0:
            return default_output
        estimated_input = estimate_request_tokens(messages, tools)
        return clamp_max_tokens_to_context(default_output, estimated_input, context_window)

    def _prepare_prompt_cache_messages(
        self,
        messages: list[Message],
        *,
        model: str,
        cache_retention: str | None = None,
    ) -> list[Message]:
        """Apply provider-appropriate message-level cache breakpoints."""
        policy = getattr(self, "_prompt_cache", "auto")
        if policy == "off" or cache_retention == "none":
            return messages
        provider_id = (getattr(self, "_provider_id", None) or "").lower()
        base_url = (getattr(self, "_base_url", None) or "").lower()
        ttl = "1h" if policy == "long" else None
        if provider_id == "anthropic":
            return _apply_anthropic_cache_breakpoints(messages, ttl=ttl, include_tool_messages=True)
        is_openrouter = provider_id == "openrouter" or "openrouter.ai" in base_url
        if is_openrouter and "claude" in model.lower():
            return _apply_anthropic_cache_breakpoints(messages, ttl=ttl, include_tool_messages=False)
        return messages

    def _resolve_prompt_cache_key(
        self,
        prompt_cache_key: str | None,
        *,
        cache_retention: str | None = None,
    ) -> str | None:
        """Return a sanitized ``prompt_cache_key`` when safe for the target provider."""
        if not prompt_cache_key or cache_retention == "none":
            return None
        policy = getattr(self, "_prompt_cache", "auto")
        if policy == "off":
            return None
        provider_id = (getattr(self, "_provider_id", None) or "").lower()
        if provider_id != "openai":
            return None
        base_url = (getattr(self, "_base_url", None) or "").lower()
        # Official OpenAI endpoints always support prompt_cache_key; for custom
        # OpenAI-compatible gateways, forward it when the user explicitly opts in
        # via prompt_cache="short" or "long".
        if "api.openai.com" in base_url or policy in {"short", "long"}:
            return prompt_cache_key[:64]
        return None

    def set_context_overflow_callback(self, callback: Any | None) -> None:
        """Set a callback invoked when local request validation detects overflow."""
        self._context_overflow_callback = callback

    def _nonstreaming_request_timeout(self) -> float | None:
        """Explicit per-request timeout for non-streaming native-timeout providers.

        The Anthropic SDK refuses non-streaming requests whose ``max_tokens``
        could exceed its default 10-minute budget unless the caller supplies an
        explicit ``timeout``, so an unbounded-output request fails client-side
        before anything is sent. Forwarding the configured request timeout
        satisfies that guard and aligns the SDK deadline with the outer call
        deadline; providers without native timeout support are left untouched.
        """
        if getattr(self.client, "TIMEOUT_SUPPORT", "unsupported") != "native":
            return None
        if self._request_timeout is not None and self._request_timeout > 0:
            return self._request_timeout
        return 600.0

    def _default_output_limit(self, model: str) -> int | None:
        """Output-token limit to send when the caller did not specify one.

        Some providers (e.g. OpenRouter) preflight requests against credit
        limits and assume worst-case output when the request carries no
        limit, so known models always send their resolved limit. Models the
        database does not know return ``None`` here: the request then carries
        no cap instead of a silent ``DEFAULT_OUTPUT_LIMIT`` cutoff, and the
        provider's own default applies.

        Anthropic is the exception: its API requires ``max_tokens`` on every
        request, and any-llm backfills its own 8192 when the field is unset —
        a worse cutoff than a deliberate modern default. Unknown Anthropic
        models therefore send ``DEFAULT_OUTPUT_LIMIT`` (32K) explicitly.
        """
        provider_id = getattr(self, "_provider_id", None)
        resolved = resolve_model_output_limit(
            model,
            provider_id=provider_id,
            model_config=getattr(self, "_model_config", None),
            base_url=getattr(self, "_base_url", None),
        )
        if resolved is None:
            _warn_unknown_output_limit(model, provider_id)
            if provider_id == "anthropic":
                return DEFAULT_OUTPUT_LIMIT
        return resolved

    def discover_gateway_metadata(self, *, timeout: float = 2.5) -> dict[str, tuple[int | None, int | None]]:
        """Best-effort one-time probe of a custom gateway's ``/models`` endpoint.

        Caches discovered ``(context_window, output_limit)`` metadata so unknown
        gateway-prefixed or custom model IDs resolve their true window without
        hardcoding or manual config.
        """
        base_url = getattr(self, "_base_url", None)
        model_config = getattr(self, "_model_config", None)
        if model_config and model_config.context_window and model_config.context_window > 0:
            return {}
        from .models_db import discover_gateway_models, is_custom_gateway_base_url

        if not isinstance(base_url, str) or not is_custom_gateway_base_url(base_url):
            return {}
        return discover_gateway_models(
            base_url,
            api_key=getattr(self, "_api_key", None),
            extra_headers=getattr(self, "_extra_headers", None),
            timeout=timeout,
        )

    def _validate_request_size(
        self,
        messages: list[Message],
        tools: list[Message] | None,
        *,
        model: str,
        max_tokens: int | None = None,
    ) -> None:
        """Reject a known-oversized request before invoking a provider SDK.

        Only enforces the local preflight guard when the context window comes
        from an authoritative source (explicit config, runtime calibration,
        gateway ``/models`` discovery, or ``models.dev`` DB). Unknown models
        using the soft default window are allowed through so the upstream
        provider acts as the source of truth and triggers reactive calibration
        and compaction if needed.
        """
        context_window, configured_output, authoritative = self._resolve_model_limits(model)
        if not authoritative:
            return

        input_tokens = estimate_request_tokens(messages, tools)
        if max_tokens is None:
            requested_output = clamp_max_tokens_to_context(configured_output, input_tokens, context_window)
        else:
            requested_output = max(0, int(max_tokens))
        output_reserve = min(requested_output, context_window)
        input_limit = max(context_window - output_reserve, 0)
        if input_tokens > input_limit:
            error = ContextOverflowError(
                input_tokens=input_tokens,
                input_limit=input_limit,
                context_window=context_window,
                output_reserve=output_reserve,
            )
            callback = getattr(self, "_context_overflow_callback", None)
            if callable(callback):
                callback(error)
            raise error

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        tools: list[Message] | None = None,
        stream_callback: Any | None = None,  # Callable[[str], None]
        **kwargs,
    ) -> LLMResponse:
        """Send chat request and return response."""
        pass

    async def achat(
        self,
        messages: list[Message],
        tools: list[Message] | None = None,
        stream_callback: Any | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send chat asynchronously, adapting legacy synchronous clients."""
        return await asyncio.to_thread(
            self.chat,
            messages,
            tools,
            stream_callback,
            **kwargs,
        )

    async def aclose(self) -> None:  # noqa: B027
        """Release resources held by the client.

        Must be awaited on the event loop that served this client's requests,
        before that loop is closed. Provider SDKs schedule transport cleanup
        from ``__del__`` on whatever loop happens to be running at GC time,
        which raises ``RuntimeError: Event loop is closed`` when the
        connections belong to an earlier, already-closed loop. The default
        implementation has nothing to release.
        """


async def _aclose_anyllm_provider(provider: Any) -> None:
    """Close the SDK client held by an any-llm provider instance.

    any-llm has no provider-level close API; each provider keeps its SDK
    client (e.g. ``openai.AsyncOpenAI``) on a ``client`` attribute, and that
    client owns the async HTTP transport. Closing is best-effort: a failing
    close must never mask the outcome of the request the client served.
    """
    for candidate in (provider, getattr(provider, "client", None)):
        if candidate is None:
            continue
        close = getattr(candidate, "aclose", None) or getattr(candidate, "close", None)
        if not callable(close):
            continue
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.debug("Failed to close LLM provider client", exc_info=True)
        return


class _StreamRouter:
    """Route streamed deltas to the content and reasoning callbacks.

    When a reasoning callback is present, ``<think>`` tags embedded in the
    content stream are split out and routed to it, so the content callback only
    ever receives user-visible text. Without a reasoning callback the legacy
    behavior is preserved: content deltas pass through unchanged.
    """

    def __init__(self, content_callback: Any, reasoning_callback: Any | None = None) -> None:
        self._content_callback = content_callback
        # ``Any`` (not ``Any | None``) so calls under the splitter guard type-check.
        self._reasoning_callback: Any = reasoning_callback
        self._splitter = _ThinkTagStreamSplitter() if reasoning_callback is not None else None

    def content(self, delta: str) -> None:
        """Route one provider content delta."""
        if self._splitter is None:
            self._content_callback(delta)
            return
        visible, thought = self._splitter.feed(delta)
        if visible:
            self._content_callback(visible)
        if thought:
            self._reasoning_callback(thought)

    def reasoning(self, delta: str) -> None:
        """Route one provider reasoning delta (no-op when unsupported)."""
        if self._reasoning_callback is not None:
            self._reasoning_callback(delta)

    def flush(self) -> None:
        """Emit text held back for partial-tag resolution at end of stream."""
        if self._splitter is None:
            return
        visible, thought = self._splitter.flush()
        if visible:
            self._content_callback(visible)
        if thought:
            self._reasoning_callback(thought)


class AnyLLMClient(BaseLLMClient):
    """Completion client for any provider supported by any-llm."""

    def __init__(
        self,
        provider: str,
        base_url: str | None,
        api_key: str | None,
        model: str,
        model_config: ModelConfig | None = None,
        extra_headers: dict[str, str] | None = None,
        request_timeout: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_as_content: bool = False,
        prompt_cache: str | None = None,
    ):
        from any_llm import AnyLLM

        client_options: dict[str, Any] = {"max_retries": 0} if provider in {"anthropic", "gmi", "openai"} else {}
        # Always send the global AnkaLoop UA; user headers override it.
        client_options["default_headers"] = default_headers(extra_headers)
        self.client = AnyLLM.create(
            provider,
            api_key=api_key,
            api_base=base_url,
            **client_options,
        )
        self.provider = provider
        self.model = model
        self._request_timeout = request_timeout
        self.reasoning_effort = normalize_reasoning_effort(reasoning_effort)
        # Legacy mode: fold reasoning into content when a step has no visible
        # content and flush reasoning-only steps into the content stream.
        self.reasoning_as_content = reasoning_as_content
        self._configure_request_limits(
            model_config=model_config,
            provider_id=provider,
            base_url=base_url,
            api_key=api_key,
            extra_headers=extra_headers,
            prompt_cache=prompt_cache,
        )

    async def aclose(self) -> None:
        """Close the underlying any-llm provider's HTTP client."""
        await _aclose_anyllm_provider(self.client)

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        stream_callback: Any | None = None,
        reasoning_callback: Any | None = None,
        **kwargs,
    ) -> LLMResponse:
        model = kwargs.pop("model", self.model)
        cache_retention = kwargs.pop("cache_retention", None)
        prompt_cache_key = kwargs.pop("prompt_cache_key", None)
        messages = _prepare_chat_completion_messages(
            messages,
            supports_images=messages_have_images(messages) and self._supports_images(model),
            anthropic_tools=getattr(self, "provider", None) == "anthropic",
        )
        output_limits = (
            kwargs.get("max_tokens"),
            kwargs.get("max_completion_tokens"),
            kwargs.get("max_output_tokens"),
        )
        self._validate_request_size(
            messages,
            tools,
            model=model,
            max_tokens=_largest_output_limit(output_limits),
        )
        if _largest_output_limit(output_limits) is None:
            default_output = self._clamp_auto_output_limit(
                self._default_output_limit(model),
                messages,
                tools,
                model=model,
            )
            if default_output is not None:
                kwargs["max_tokens"] = default_output
        prepared_messages = self._prepare_prompt_cache_messages(
            messages,
            model=model,
            cache_retention=cache_retention,
        )
        resolved_cache_key = self._resolve_prompt_cache_key(
            prompt_cache_key,
            cache_retention=cache_retention,
        )
        callback = stream_callback
        stream = callback is not None
        params: dict[str, Any] = {
            "model": model,
            "messages": prepared_messages,
            "stream": stream,
            "allow_running_loop": True,
            **kwargs,
        }
        if resolved_cache_key is not None:
            params.setdefault("prompt_cache_key", resolved_cache_key)
        if not stream:
            timeout = self._nonstreaming_request_timeout()
            if timeout is not None:
                params.setdefault("timeout", timeout)
        if self.reasoning_effort is not None:
            params.setdefault("reasoning_effort", self.reasoning_effort)
        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"

        if stream:
            assert callback is not None
            # Streaming mode. In legacy mode (reasoning_as_content) the reasoning
            # callback is unused and reasoning folds into the content stream.
            router = _StreamRouter(callback, None if self.reasoning_as_content else reasoning_callback)
            accumulated_content = []
            accumulated_reasoning = []
            tool_calls_chunks: dict[int, dict[str, Any]] = {}  # index -> accumulated chunk
            finish_reason = None
            usage = None

            response = self.client.completion(**params)

            for chunk in response:
                chunk_usage = _response_field(chunk, "usage")
                if chunk_usage is not None:
                    usage = _openai_chat_usage(chunk_usage)
                # Some APIs (e.g., DeepSeek) may return chunks with empty choices
                choices = _response_field(chunk, "choices")
                if not choices:
                    continue
                delta = _response_field(choices[0], "delta")
                # Only the terminal chunk carries a finish reason; keep it once
                # seen so trailing metadata chunks cannot blank it out.
                chunk_finish_reason = _response_field(choices[0], "finish_reason")
                if chunk_finish_reason:
                    finish_reason = chunk_finish_reason

                # Handle content
                delta_content = _response_field(delta, "content")
                if delta_content:
                    router.content(delta_content)
                    accumulated_content.append(delta_content)

                # Handle thinking (if present in specific fields)
                delta_reasoning = _reasoning_content(delta)
                if delta_reasoning:
                    router.reasoning(delta_reasoning)
                    accumulated_reasoning.append(delta_reasoning)

                # Handle tool calls (accumulate them)
                delta_tool_calls = _response_field(delta, "tool_calls")
                if delta_tool_calls:
                    for tc in delta_tool_calls:
                        idx = _response_field(tc, "index", 0)
                        if idx not in tool_calls_chunks:
                            tool_calls_chunks[idx] = {"id": "", "name": "", "arguments": "", "extra_content": None}

                        tool_call_id = _response_field(tc, "id")
                        if tool_call_id:
                            tool_calls_chunks[idx]["id"] += tool_call_id
                        function = _response_field(tc, "function")
                        if function:
                            name = _response_field(function, "name")
                            arguments = _response_field(function, "arguments")
                            if name:
                                tool_calls_chunks[idx]["name"] += name
                            if arguments:
                                tool_calls_chunks[idx]["arguments"] += arguments
                        extra_content = _extra_content(tc)
                        if extra_content is not None:
                            tool_calls_chunks[idx]["extra_content"] = extra_content

            if finish_reason is None:
                # Dropped connection, proxy timeout, or provider abort: the
                # accumulated text is partial and must not become the answer.
                raise IncompleteStreamError()

            router.flush()

            # Reconstruct full response
            content = "".join(accumulated_content) if accumulated_content else None
            reasoning_text = "".join(accumulated_reasoning) if accumulated_reasoning else None

            tool_calls = []
            if tool_calls_chunks:
                for idx in sorted(tool_calls_chunks.keys()):
                    tc = tool_calls_chunks[idx]
                    tool_call: dict[str, Any] = {"id": tc["id"], "name": tc["name"], "arguments": tc["arguments"]}
                    if tc.get("extra_content"):
                        tool_call["extra_content"] = tc["extra_content"]
                    tool_calls.append(tool_call)

            if self.reasoning_as_content and reasoning_text and not content and not tool_calls:
                callback(reasoning_text)

            thinking, content = _split_response_content(
                content,
                reasoning_text,
                allow_reasoning_as_content=self.reasoning_as_content and not tool_calls,
            )

            return LLMResponse(
                content=content,
                tool_calls=tool_calls if tool_calls else None,
                stop_reason=finish_reason,
                thinking=thinking,
                usage=usage,
            )

        else:
            resp = self.client.completion(**params)
            first_choice = _first_chat_choice(resp)
            msg = _response_field(first_choice, "message")
            if msg is None:
                raise ValueError("Provider returned a chat completion choice without a message.")

            tool_calls = None
            message_tool_calls = _response_field(msg, "tool_calls")
            if message_tool_calls:
                tool_calls = [
                    (
                        {
                            "id": _response_field(tc, "id"),
                            "name": _response_field(_response_field(tc, "function"), "name"),
                            "arguments": _response_field(_response_field(tc, "function"), "arguments", "{}"),
                        }
                        | ({"extra_content": extra} if (extra := _extra_content(tc)) else {})
                    )
                    for tc in message_tool_calls
                ]

            # Extract thinking content
            thinking, content = _split_response_content(
                _response_field(msg, "content"),
                _reasoning_content(msg),
                allow_reasoning_as_content=self.reasoning_as_content and tool_calls is None,
            )

            return LLMResponse(
                content=content,
                tool_calls=tool_calls,
                stop_reason=_response_field(first_choice, "finish_reason"),
                thinking=thinking,
                usage=_openai_chat_usage(_response_field(resp, "usage")),
            )

    async def achat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        stream_callback: Any | None = None,
        reasoning_callback: Any | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send a cancellable asynchronous completion request."""
        model = kwargs.pop("model", self.model)
        cache_retention = kwargs.pop("cache_retention", None)
        prompt_cache_key = kwargs.pop("prompt_cache_key", None)
        messages = _prepare_chat_completion_messages(
            messages,
            supports_images=messages_have_images(messages) and self._supports_images(model),
            anthropic_tools=getattr(self, "provider", None) == "anthropic",
        )
        output_limits = (
            kwargs.get("max_tokens"),
            kwargs.get("max_completion_tokens"),
            kwargs.get("max_output_tokens"),
        )
        self._validate_request_size(
            messages,
            tools,
            model=model,
            max_tokens=_largest_output_limit(output_limits),
        )
        if _largest_output_limit(output_limits) is None:
            default_output = self._clamp_auto_output_limit(
                self._default_output_limit(model),
                messages,
                tools,
                model=model,
            )
            if default_output is not None:
                kwargs["max_tokens"] = default_output
        prepared_messages = self._prepare_prompt_cache_messages(
            messages,
            model=model,
            cache_retention=cache_retention,
        )
        resolved_cache_key = self._resolve_prompt_cache_key(
            prompt_cache_key,
            cache_retention=cache_retention,
        )
        params: dict[str, Any] = {
            "model": model,
            "messages": prepared_messages,
            "stream": stream_callback is not None,
            **kwargs,
        }
        if resolved_cache_key is not None:
            params.setdefault("prompt_cache_key", resolved_cache_key)
        if stream_callback is None:
            timeout = self._nonstreaming_request_timeout()
            if timeout is not None:
                params.setdefault("timeout", timeout)
        if self.reasoning_effort is not None:
            params.setdefault("reasoning_effort", self.reasoning_effort)
        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"

        if stream_callback is None:
            response = await self.client.acompletion(**params)
            first_choice = _first_chat_choice(response)
            message = _response_field(first_choice, "message")
            if message is None:
                raise ValueError("Provider returned a chat completion choice without a message.")
            message_tool_calls = _response_field(message, "tool_calls")
            tool_calls = None
            if message_tool_calls:
                tool_calls = [
                    (
                        {
                            "id": _response_field(call, "id"),
                            "name": _response_field(_response_field(call, "function"), "name"),
                            "arguments": _response_field(
                                _response_field(call, "function"),
                                "arguments",
                                "{}",
                            ),
                        }
                        | ({"extra_content": extra} if (extra := _extra_content(call)) else {})
                    )
                    for call in message_tool_calls
                ]
            thinking, content = _split_response_content(
                _response_field(message, "content"),
                _reasoning_content(message),
                allow_reasoning_as_content=self.reasoning_as_content and tool_calls is None,
            )
            return LLMResponse(
                content=content,
                tool_calls=tool_calls,
                stop_reason=_response_field(first_choice, "finish_reason"),
                thinking=thinking,
                usage=_openai_chat_usage(_response_field(response, "usage")),
            )

        router = _StreamRouter(stream_callback, None if self.reasoning_as_content else reasoning_callback)
        accumulated_content: list[str] = []
        accumulated_reasoning: list[str] = []
        tool_call_chunks: dict[int, dict[str, Any]] = {}
        finish_reason = None
        usage = None
        response_stream = await self.client.acompletion(**params)
        async for chunk in response_stream:
            chunk_usage = _response_field(chunk, "usage")
            if chunk_usage is not None:
                usage = _openai_chat_usage(chunk_usage)
            choices = _response_field(chunk, "choices")
            if not choices:
                continue
            delta = _response_field(choices[0], "delta")
            # Only the terminal chunk carries a finish reason; keep it once
            # seen so trailing metadata chunks cannot blank it out.
            chunk_finish_reason = _response_field(choices[0], "finish_reason")
            if chunk_finish_reason:
                finish_reason = chunk_finish_reason
            content = _response_field(delta, "content")
            if content:
                router.content(content)
                accumulated_content.append(content)
            reasoning = _reasoning_content(delta)
            if reasoning:
                router.reasoning(reasoning)
                accumulated_reasoning.append(reasoning)
            for call in _response_field(delta, "tool_calls", []) or []:
                index = _response_field(call, "index", 0)
                current = tool_call_chunks.setdefault(
                    index,
                    {"id": "", "name": "", "arguments": "", "extra_content": None},
                )
                current["id"] += _response_field(call, "id", "") or ""
                function = _response_field(call, "function")
                if function:
                    current["name"] += _response_field(function, "name", "") or ""
                    current["arguments"] += _response_field(function, "arguments", "") or ""
                extra = _extra_content(call)
                if extra is not None:
                    current["extra_content"] = extra

        if finish_reason is None:
            # Dropped connection, proxy timeout, or provider abort: the
            # accumulated text is partial and must not become the answer.
            raise IncompleteStreamError()

        router.flush()

        content_text = "".join(accumulated_content) or None
        reasoning_text = "".join(accumulated_reasoning) or None
        tool_calls = [
            ({k: v for k, v in chunk.items() if k != "extra_content" or v})
            for chunk in (tool_call_chunks[index] for index in sorted(tool_call_chunks))
        ] or None
        if self.reasoning_as_content and reasoning_text and not content_text and not tool_calls:
            stream_callback(reasoning_text)
        thinking, content_text = _split_response_content(
            content_text,
            reasoning_text,
            allow_reasoning_as_content=self.reasoning_as_content and tool_calls is None,
        )
        return LLMResponse(
            content=content_text,
            tool_calls=tool_calls,
            stop_reason=finish_reason,
            thinking=thinking,
            usage=usage,
        )


class OpenAIClient(AnyLLMClient):
    """Backward-compatible OpenAI completion client."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        model_config: ModelConfig | None = None,
        extra_headers: dict[str, str] | None = None,
        request_timeout: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_as_content: bool = False,
        prompt_cache: str | None = None,
    ):
        super().__init__(
            "openai",
            base_url,
            api_key,
            model,
            model_config,
            extra_headers,
            request_timeout,
            reasoning_effort,
            reasoning_as_content,
            prompt_cache,
        )


class AnthropicClient(AnyLLMClient):
    """Backward-compatible Anthropic completion client."""

    def __init__(
        self,
        api_key: str | None,
        model: str,
        base_url: str | None = None,
        model_config: ModelConfig | None = None,
        extra_headers: dict[str, str] | None = None,
        request_timeout: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_as_content: bool = False,
        prompt_cache: str | None = None,
    ):
        super().__init__(
            "anthropic",
            base_url,
            api_key,
            model,
            model_config,
            extra_headers,
            request_timeout,
            reasoning_effort,
            reasoning_as_content,
            prompt_cache,
        )


class OpenAIResponsesClient(BaseLLMClient):
    """OpenAI Responses API client backed by any-llm."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        model_config: ModelConfig | None = None,
        extra_headers: dict[str, str] | None = None,
        request_timeout: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_as_content: bool = False,
        prompt_cache: str | None = None,
    ):
        from any_llm import AnyLLM

        client_options: dict[str, Any] = {"max_retries": 0}
        # Always send the global AnkaLoop UA; user headers override it.
        client_options["default_headers"] = default_headers(extra_headers)
        self.client = AnyLLM.create(
            "openai",
            api_key=api_key,
            api_base=base_url,
            **client_options,
        )
        self.model = model
        self._request_timeout = request_timeout
        self.reasoning_effort = normalize_reasoning_effort(reasoning_effort)
        # Stored for interface uniformity; this client never folded reasoning
        # into content, so there is no legacy behavior to preserve here.
        self.reasoning_as_content = reasoning_as_content
        self._configure_request_limits(
            model_config=model_config,
            provider_id="openai",
            base_url=base_url,
            api_key=api_key,
            extra_headers=extra_headers,
            prompt_cache=prompt_cache,
        )

    async def aclose(self) -> None:
        """Close the underlying any-llm provider's HTTP client."""
        await _aclose_anyllm_provider(self.client)

    def chat(
        self,
        messages: list[Message],
        tools: list[Message] | None = None,
        stream_callback: Any | None = None,
        reasoning_callback: Any | None = None,
        **kwargs,
    ) -> LLMResponse:
        # Convert tools to Responses API format
        resp_tools = None
        if tools:
            resp_tools = [
                {
                    "type": "function",
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "parameters": t["function"].get("parameters", {}),
                }
                for t in tools
            ]

        model = kwargs.pop("model", self.model)
        cache_retention = kwargs.pop("cache_retention", None)
        prompt_cache_key = kwargs.pop("prompt_cache_key", None)
        max_tokens = kwargs.pop("max_tokens", None)
        output_limit = _largest_output_limit((max_tokens, kwargs.get("max_output_tokens")))
        self._validate_request_size(
            messages,
            tools,
            model=model,
            max_tokens=output_limit,
        )
        if output_limit is None:
            max_tokens = self._clamp_auto_output_limit(
                self._default_output_limit(model),
                messages,
                tools,
                model=model,
            )
        resolved_cache_key = self._resolve_prompt_cache_key(
            prompt_cache_key,
            cache_retention=cache_retention,
        )
        params: dict[str, Any] = {
            "model": model,
            "input_data": cast(
                Any,
                _responses_input_items(
                    messages,
                    supports_images=messages_have_images(messages) and self._supports_images(model),
                ),
            ),
            "tools": resp_tools,
            "allow_running_loop": True,
            **kwargs,
        }
        if resolved_cache_key is not None:
            params.setdefault("prompt_cache_key", resolved_cache_key)
        if self.reasoning_effort is not None:
            params.setdefault("reasoning", {"effort": self.reasoning_effort})
        if max_tokens is not None:
            params["max_output_tokens"] = max_tokens
        if stream_callback is None:
            timeout = self._nonstreaming_request_timeout()
            if timeout is not None:
                params.setdefault("timeout", timeout)

        if stream_callback:
            completed_response = None
            for event in self.client.responses(stream=True, **params):
                event_type = _response_field(event, "type")
                if event_type == "response.output_text.delta":
                    delta = _response_field(event, "delta")
                    if delta:
                        stream_callback(delta)
                elif event_type in {"response.reasoning_summary_text.delta", "response.reasoning_text.delta"}:
                    delta = _response_field(event, "delta")
                    if delta and reasoning_callback is not None:
                        reasoning_callback(delta)
                elif event_type == "response.completed":
                    completed_response = _response_field(event, "response")
            if completed_response is None:
                # The stream ended without a terminal event (dropped or aborted).
                raise IncompleteStreamError()
            return self._parse_response(completed_response)

        resp = self.client.responses(**params)
        return self._parse_response(resp)

    async def achat(
        self,
        messages: list[Message],
        tools: list[Message] | None = None,
        stream_callback: Any | None = None,
        reasoning_callback: Any | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send a cancellable asynchronous Responses API request."""
        response_tools = None
        if tools:
            response_tools = [
                {
                    "type": "function",
                    "name": tool["function"]["name"],
                    "description": tool["function"].get("description", ""),
                    "parameters": tool["function"].get("parameters", {}),
                }
                for tool in tools
            ]
        model = kwargs.pop("model", self.model)
        cache_retention = kwargs.pop("cache_retention", None)
        prompt_cache_key = kwargs.pop("prompt_cache_key", None)
        max_tokens = kwargs.pop("max_tokens", None)
        output_limit = _largest_output_limit((max_tokens, kwargs.get("max_output_tokens")))
        self._validate_request_size(
            messages,
            tools,
            model=model,
            max_tokens=output_limit,
        )
        if output_limit is None:
            max_tokens = self._clamp_auto_output_limit(
                self._default_output_limit(model),
                messages,
                tools,
                model=model,
            )
        resolved_cache_key = self._resolve_prompt_cache_key(
            prompt_cache_key,
            cache_retention=cache_retention,
        )
        params: dict[str, Any] = {
            "model": model,
            "input_data": cast(
                Any,
                _responses_input_items(
                    messages,
                    supports_images=messages_have_images(messages) and self._supports_images(model),
                ),
            ),
            "tools": response_tools,
            **kwargs,
        }
        if resolved_cache_key is not None:
            params.setdefault("prompt_cache_key", resolved_cache_key)
        if self.reasoning_effort is not None:
            params.setdefault("reasoning", {"effort": self.reasoning_effort})
        if max_tokens is not None:
            params["max_output_tokens"] = max_tokens
        if stream_callback is None:
            timeout = self._nonstreaming_request_timeout()
            if timeout is not None:
                params.setdefault("timeout", timeout)
            return self._parse_response(await self.client.aresponses(**params))

        completed_response = None
        events = await self.client.aresponses(stream=True, **params)
        async for event in events:
            event_type = _response_field(event, "type")
            if event_type == "response.output_text.delta":
                delta = _response_field(event, "delta")
                if delta:
                    stream_callback(delta)
            elif event_type in {"response.reasoning_summary_text.delta", "response.reasoning_text.delta"}:
                delta = _response_field(event, "delta")
                if delta and reasoning_callback is not None:
                    reasoning_callback(delta)
            elif event_type == "response.completed":
                completed_response = _response_field(event, "response")
        if completed_response is None:
            # The stream ended without a terminal event (dropped or aborted).
            raise IncompleteStreamError()
        return self._parse_response(completed_response)

    @staticmethod
    def _convert_messages(messages: list[Message], *, supports_images: bool = False) -> list[Message]:
        """Convert AnkaLoop chat history to Responses input items."""
        return _responses_input_items(messages, supports_images=supports_images)

    @staticmethod
    def _parse_response(resp: Any) -> LLMResponse:
        """Normalize an any-llm Responses result."""

        # Parse response
        content_parts = []
        reasoning_parts = []
        tool_calls = []

        for item in _response_field(resp, "output", []):
            if _response_field(item, "type") == "message":
                for block in _response_field(item, "content", []):
                    if _response_field(block, "type") == "output_text":
                        content_parts.append(_response_field(block, "text", ""))
            elif _response_field(item, "type") == "reasoning":
                for block in _response_field(item, "summary", []) or []:
                    if _response_field(block, "type") == "summary_text":
                        reasoning_parts.append(_response_field(block, "text", ""))
                for block in _response_field(item, "content", []) or []:
                    if _response_field(block, "type") == "reasoning_text":
                        reasoning_parts.append(_response_field(block, "text", ""))
            elif _response_field(item, "type") == "function_call":
                tool_calls.append(
                    {
                        "id": _response_field(item, "call_id"),
                        "name": _response_field(item, "name"),
                        "arguments": _response_field(item, "arguments", "{}"),
                    }
                )

        reasoning_text = "\n".join(part for part in reasoning_parts if part)
        return LLMResponse(
            content="\n".join(content_parts) if content_parts else None,
            tool_calls=tool_calls if tool_calls else None,
            stop_reason=_response_field(resp, "stop_reason") or _response_field(resp, "status"),
            thinking=reasoning_text or None,
            usage=_responses_usage(_response_field(resp, "usage")),
        )


def _resolve_config_api_key(cfg: ChatConfig | None) -> str | None:
    """Resolve the configured API key, preferring ``api_key_command`` when set.

    A failing command falls back to the static ``api_key`` when one is
    configured; otherwise the error surfaces so misconfiguration is loud.
    """
    if cfg is None:
        return None
    if cfg.api_key_command:
        try:
            return resolve_api_key_command(cfg.api_key_command, ttl_seconds=cfg.api_key_command_ttl_seconds)
        except ApiKeyCommandError:
            if cfg.api_key is None:
                raise
            logger.warning("api_key_command failed; falling back to static api_key", exc_info=True)
    return cfg.api_key


def _build_request_headers(
    *,
    base_url: str | None,
    api_type: str | None,
    extra_headers: dict[str, str] | None,
    auth_header: str | None = None,
    api_key: str | None = None,
) -> dict[str, str] | None:
    """Combine configured headers with automatic OpenRouter app attribution.

    OpenRouter associates API usage with an app via the HTTP-Referer /
    X-OpenRouter-Title headers (see https://openrouter.ai/docs/app-attribution).
    When the target is an OpenRouter endpoint, inject defaults so AnkaLoop
    usage is attributed to the project; explicit user headers always win.

    When ``auth_header`` is configured (e.g. ``"Authorization: Bearer
    {api_key}"``), it is rendered with the resolved key and overrides any
    same-named entry from ``extra_headers``.
    """
    headers: dict[str, str] = dict(extra_headers) if extra_headers else {}
    if auth_header:
        name, value = format_auth_header(auth_header, api_key or "")
        headers[name] = value
    is_openrouter = bool(base_url and "openrouter.ai" in base_url) or api_type == "openrouter"
    if is_openrouter:
        headers.setdefault(
            "HTTP-Referer",
            os.environ.get("ANKA_APP_URL", "https://github.com/tao12345666333/ankaloop"),
        )
        headers.setdefault("X-OpenRouter-Title", os.environ.get("ANKA_APP_NAME", "AnkaLoop"))
        categories = os.environ.get("ANKA_APP_CATEGORIES")
        if categories is None:
            headers.setdefault("X-OpenRouter-Categories", "personal-agent,cli-agent")
        elif categories:
            headers.setdefault("X-OpenRouter-Categories", categories)
    return headers or None


def create_llm_client(cfg: ChatConfig | None) -> BaseLLMClient:
    """Create an any-llm client based on config.

    api_type options:
    - Any any-llm provider ID, such as "openai", "anthropic", or "gmi"
    - "openai_responses": OpenAI Responses API
    """
    api_type = (cfg.api_type if cfg else None) or os.environ.get("ANKA_API_TYPE", "openai")
    model = (cfg.model if cfg else None) or os.environ.get("ANKA_CHAT_MODEL") or "gpt-5.5"
    model_config = cfg.model_config if cfg else None
    if model_config and model_config.model_id and model_config.model_id != model:
        model_config = None
    config_api_key = _resolve_config_api_key(cfg)
    auth_header = cfg.auth_header if cfg else None
    request_timeout = cfg.request_timeout_seconds if cfg else None
    reasoning_effort = (cfg.reasoning_effort if cfg else None) or os.environ.get("ANKA_REASONING_EFFORT")
    reasoning_as_content = bool(cfg.reasoning_as_content) if cfg else False
    prompt_cache = (cfg.prompt_cache if cfg else None) or os.environ.get("ANKA_PROMPT_CACHE") or "auto"

    if api_type == "openai_responses":
        responses_base_url = (cfg.base_url if cfg else None) or os.environ.get(
            "ANKA_OPENAI_BASE", "https://api.openai.com/v1"
        )
        api_key = config_api_key or os.environ.get("OPENAI_API_KEY")
        return OpenAIResponsesClient(
            base_url=responses_base_url,
            api_key=api_key,
            model=model,
            model_config=model_config,
            extra_headers=_build_request_headers(
                base_url=responses_base_url,
                api_type=api_type,
                extra_headers=cfg.extra_headers if cfg else None,
                auth_header=auth_header,
                api_key=api_key,
            ),
            request_timeout=request_timeout,
            reasoning_effort=reasoning_effort,
            reasoning_as_content=reasoning_as_content,
            prompt_cache=prompt_cache,
        )

    base_url: str | None = cfg.base_url if cfg else None
    if api_type == "openai":
        base_url = base_url or os.environ.get("ANKA_OPENAI_BASE", "https://api.openai.com/v1")
    api_key = config_api_key
    if api_type == "openai":
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
    elif api_type == "gmi":
        api_key = api_key or os.environ.get("GMI_API_KEY") or os.environ.get("OPENAI_API_KEY")

    if api_type == "openai":
        assert base_url is not None
        return OpenAIClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            model_config=model_config,
            extra_headers=_build_request_headers(
                base_url=base_url,
                api_type=api_type,
                extra_headers=cfg.extra_headers if cfg else None,
                auth_header=auth_header,
                api_key=api_key,
            ),
            request_timeout=request_timeout,
            reasoning_effort=reasoning_effort,
            reasoning_as_content=reasoning_as_content,
            prompt_cache=prompt_cache,
        )
    if api_type == "anthropic":
        return AnthropicClient(
            base_url=base_url,
            api_key=api_key,
            model=model,
            model_config=model_config,
            extra_headers=_build_request_headers(
                base_url=base_url,
                api_type=api_type,
                extra_headers=cfg.extra_headers if cfg else None,
                auth_header=auth_header,
                api_key=api_key,
            ),
            request_timeout=request_timeout,
            reasoning_effort=reasoning_effort,
            reasoning_as_content=reasoning_as_content,
            prompt_cache=prompt_cache,
        )
    return AnyLLMClient(
        provider=api_type,
        base_url=base_url,
        api_key=api_key,
        model=model,
        model_config=model_config,
        extra_headers=_build_request_headers(
            base_url=base_url,
            api_type=api_type,
            extra_headers=cfg.extra_headers if cfg else None,
            auth_header=auth_header,
            api_key=api_key,
        ),
        request_timeout=request_timeout,
        reasoning_effort=reasoning_effort,
        reasoning_as_content=reasoning_as_content,
        prompt_cache=prompt_cache,
    )
