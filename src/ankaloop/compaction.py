"""
Smart Context Compaction for AnkaLoop.

This module provides intelligent context compaction that dynamically adjusts
thresholds based on the model's context window size. It supports multiple
compaction strategies and integrates with the event bus for monitoring.

Key Features:
- Dynamic threshold based on model context windows
- Multiple compaction strategies (summary, truncate, sliding window)
- Token estimation with tiktoken support
- Preservation of important context (recent messages, tool results)
- Event emission for monitoring compaction events
- Configurable safety margins

Built-in Fallback Models (when models.dev unavailable):
- OpenAI: GPT-5.5+ / GPT-6 (1.05M)
- Anthropic: Claude 5.x (1M)
- Google: Gemini 3.6+ (1M)
- DeepSeek: DeepSeek-V4+ (1M)
- ZAI/GLM: GLM-5.2+ (1M)
- Moonshot: Kimi K3+ (1M), MiniMax: M3+ (1M)

Older releases and families without a curated entry (Grok, Mistral, Qwen)
fall back to the models.dev cache, then a per-family heuristic.

Example:
    from ankaloop.compaction import SmartCompactor, get_model_context_window

    # Get context window for model
    ctx_window = get_model_context_window("gpt-5.5")  # 1050000

    # Create compactor
    compactor = SmartCompactor(client, model="gpt-5.5")

    # Check if compaction needed
    if compactor.should_compact(messages):
        compacted = await compactor.compact_async(messages)
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .config import ModelConfig
    from .session_state import CanonicalTurn

logger = logging.getLogger(__name__)

ContextWindowSource = Literal["config", "calibrated", "gateway", "database", "builtin", "heuristic", "default"]

_SUMMARY_TRUNCATING_STOP_REASONS = frozenset(
    {"length", "max_tokens", "max_output_tokens", "incomplete", "model_context_window_exceeded"}
)
_COMPACTED_PREFIX_MARKERS = (
    "[Previous context compacted",
    "[Previous committed turns compacted]",
    "[Earlier context compacted",
)


@dataclass(frozen=True)
class ContextWindowResolution:
    """Resolved context window along with the trustworthiness of its source."""

    window: int
    source: ContextWindowSource

    @property
    def is_authoritative(self) -> bool:
        """True when the window comes from an explicit or verified source."""
        return self.source in {"config", "calibrated", "gateway", "database", "builtin"}


class CompactionError(RuntimeError):
    """Raised when LLM summarization fails strict quality validation."""


_CALIBRATED_WINDOWS_LOCK = threading.Lock()
_CALIBRATED_WINDOWS: dict[tuple[str | None, str], int] = {}
_GATEWAY_METADATA_LOCK = threading.Lock()
# Maps (normalized_base_url, model_lower) -> (context_window | None, output_limit | None).
_GATEWAY_MODEL_METADATA: dict[tuple[str, str], tuple[int | None, int | None]] = {}
_TIKTOKEN_ENCODING: Any | None = None
_TIKTOKEN_UNAVAILABLE = False


def _normalize_base_url(base_url: str | None) -> str | None:
    if not base_url:
        return None
    return base_url.strip().rstrip("/").lower() or None


def calibrate_model_context_window(
    model: str,
    window: int,
    *,
    base_url: str | None = None,
    provider_id: str | None = None,
) -> int:
    """Record a runtime-learned context window discovered from provider feedback.

    When a gateway or provider rejects a request with a context-overflow error,
    recording the discovered limit ensures subsequent compaction thresholds and
    ``max_tokens`` clamping adapt immediately without hardcoding model IDs.
    """
    cleaned = max(1024, int(window))
    norm_url = _normalize_base_url(base_url)
    model_key = model.strip().lower()
    scope_key = norm_url or (provider_id.strip().lower() if provider_id else None)
    with _CALIBRATED_WINDOWS_LOCK:
        for key in ((scope_key, model_key), (None, model_key)):
            existing = _CALIBRATED_WINDOWS.get(key)
            _CALIBRATED_WINDOWS[key] = cleaned if existing is None else min(existing, cleaned)
        return _CALIBRATED_WINDOWS[(scope_key, model_key)]


def get_calibrated_context_window(
    model: str,
    *,
    base_url: str | None = None,
    provider_id: str | None = None,
) -> int | None:
    """Return a runtime-calibrated context window for ``model``, if known."""
    norm_url = _normalize_base_url(base_url)
    model_key = model.strip().lower()
    scope_key = norm_url or (provider_id.strip().lower() if provider_id else None)
    with _CALIBRATED_WINDOWS_LOCK:
        if scope_key is not None and (scope_key, model_key) in _CALIBRATED_WINDOWS:
            return _CALIBRATED_WINDOWS[(scope_key, model_key)]
        return _CALIBRATED_WINDOWS.get((None, model_key))


def clear_calibrated_context_windows() -> None:
    """Clear runtime-calibrated context windows (primarily for tests)."""
    with _CALIBRATED_WINDOWS_LOCK:
        _CALIBRATED_WINDOWS.clear()


def register_gateway_model_metadata(
    base_url: str,
    model: str,
    *,
    context_window: int | None = None,
    output_limit: int | None = None,
) -> None:
    """Cache model limits discovered from an AI gateway's ``/models`` endpoint."""
    norm_url = _normalize_base_url(base_url)
    model_key = model.strip().lower()
    if not norm_url or not model_key:
        return
    ctx = int(context_window) if context_window and int(context_window) >= 1024 else None
    out = int(output_limit) if output_limit and int(output_limit) > 0 else None
    if ctx is None and out is None:
        return
    with _GATEWAY_METADATA_LOCK:
        _GATEWAY_MODEL_METADATA[(norm_url, model_key)] = (ctx, out)


def get_gateway_model_metadata(
    model: str,
    *,
    base_url: str | None = None,
) -> tuple[int | None, int | None]:
    """Return ``(context_window, output_limit)`` discovered from ``base_url``."""
    norm_url = _normalize_base_url(base_url)
    model_key = model.strip().lower()
    if not norm_url or not model_key:
        return None, None
    with _GATEWAY_METADATA_LOCK:
        return _GATEWAY_MODEL_METADATA.get((norm_url, model_key), (None, None))


def clear_gateway_model_metadata() -> None:
    """Clear cached gateway ``/models`` metadata (primarily for tests)."""
    with _GATEWAY_METADATA_LOCK:
        _GATEWAY_MODEL_METADATA.clear()


# Model context window sizes (in tokens) - Built-in fallback models.
#
# Used when the models.dev cache is unavailable (offline first run, failed
# fetch, `models_db` import error). Values mirror models.dev so an offline
# lookup resolves to the same window as an online one; a per-model
# ``model_config.context_window`` override remains the escape hatch for
# gateways that serve a narrower window than the upstream API.
#
# Only the current generation of each family is listed, from the oldest
# release still worth answering for: GPT-5.5+, Claude 5+, Gemini 3.6+,
# GLM-5.2+, DeepSeek-V4+, MiniMax-M3+ and Kimi-K3+. Older models, and
# families without a curated entry (Grok, Mistral, Qwen), are left to the
# cache and the heuristics below instead of being pinned to a stale number.
#
# Keys are matched as lowercase substrings, so provider prefixes
# ("openai/gpt-5.5") and dated snapshots ("gpt-5.5-2026-05-13") resolve too.
# Longer keys are tried first, which keeps "gpt-5.5-pro" from being answered
# by "gpt-5.5".
MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    # OpenAI. Every GPT-5.5+ model ships a 1.05M window, including the GPT-6
    # generation; "gpt-5.5" also covers "gpt-5.5-pro" and dated snapshots.
    "gpt-5.5": 1_050_000,
    "gpt-5.6": 1_050_000,
    "gpt-6": 1_050_000,
    # Anthropic. Claude 4.x stays out of the table; the heuristic answers it.
    "claude-opus-5": 1_000_000,
    "claude-sonnet-5": 1_000_000,
    "claude-haiku-5": 1_000_000,
    "claude-fable-5": 1_000_000,
    "claude-mythos-5": 1_000_000,
    # Google. Gemini 3.6 is the oldest generation listed; every later release
    # (3.7, 3.8, 4.x) keeps the 1M window.
    "gemini-3.6": 1_048_576,
    "gemini-3.7": 1_048_576,
    "gemini-3.8": 1_048_576,
    "gemini-4": 1_048_576,
    # DeepSeek. V4 and its flash/pro variants share a 1M window.
    "deepseek-v4": 1_048_576,
    # ZAI/GLM. GLM-5.2 widened the window to 1M and later releases kept it.
    "glm-5.2": 1_000_000,
    "glm-5.3": 1_000_000,
    # Moonshot/Kimi.
    "kimi-k3": 1_048_576,
    # MiniMax. M3 and later (M3.1, ...) moved to 1M.
    "minimax-m3": 1_000_000,
}

# Longest key first so a specific entry always wins over a shorter prefix
# ("gpt-5.5-pro" before "gpt-5.5", "glm-5.2" before "glm-5").
_MODEL_KEYS_BY_LENGTH: tuple[str, ...] = tuple(sorted(MODEL_CONTEXT_WINDOWS, key=len, reverse=True))

# Substrings that mark a non-conversational variant of a family (embeddings,
# text-to-speech, image generation). See the heuristic in
# :func:`get_model_context_window`.
_NON_CONVERSATIONAL_MARKERS = ("embedding", "tts", "-image", "-imagine", "-vision-ocr")

# First version segment of a key ("claude-opus-5" -> 5, "gemini-3.6" -> 3).
_VERSION_SEGMENT = re.compile(r"\d+")

# Default context window for unknown models
DEFAULT_CONTEXT_WINDOW = 200_000
# Fallback output-token limit for unknown models. 32K matches the current
# model landscape (models.dev: ~80% of models allow >=32K output, median 128K);
# the previous 8192 under-reserved output space in request-size preflight now
# that unknown models send no explicit cap. Single source of truth; models_db
# re-exports it.
DEFAULT_OUTPUT_LIMIT = 32768


def match_builtin_context_window(model: str) -> int | None:
    """Resolve a context window from the built-in table, or ``None``.

    A key answers a model id only when the model carries the same version
    segment the key does, so the current-generation entries cannot be
    borrowed by an older release: ``claude-opus-5`` answers
    ``anthropic/claude-opus-5-5`` but not ``claude-opus-4-5``, and ``gemini-4``
    answers ``gemini-4-argon`` but not ``gemini-2.5-pro``. Any prefix is
    allowed, so a gateway-style id such as ``group/deepseek-v4-flash``
    resolves.

    Unlike :func:`get_model_context_window` this never falls back to a family
    heuristic or the default, so callers can tell "the table knows this model"
    apart from "nothing matched".
    """
    model_lower = model.lower()
    for known_model in _MODEL_KEYS_BY_LENGTH:
        position = model_lower.find(known_model)
        if position < 0:
            continue
        key_version = _VERSION_SEGMENT.search(known_model)
        if key_version is None:
            return MODEL_CONTEXT_WINDOWS[known_model]
        after_key = _VERSION_SEGMENT.match(model_lower, position + len(known_model))
        if after_key is None or after_key.group() == key_version.group():
            return MODEL_CONTEXT_WINDOWS[known_model]
    return None


class CompactionStrategy(Enum):
    """Strategies for context compaction."""

    SUMMARY = "summary"  # Use LLM to summarize old messages
    TRUNCATE = "truncate"  # Simple truncation of old messages
    SLIDING_WINDOW = "sliding_window"  # Keep a sliding window of recent messages
    HYBRID = "hybrid"  # Combination of summary and sliding window


@dataclass
class CompactionConfig:
    """Configuration for context compaction.

    Attributes:
        strategy: Compaction strategy to use
        threshold_ratio: Trigger compaction when usage exceeds this ratio of context window
        target_ratio: Aim to reduce context to this ratio after compaction
        preserve_last: Number of recent user/assistant messages to preserve
        preserve_tool_results: Whether to preserve recent tool results
        max_tool_results: Maximum number of tool results to preserve
        min_tokens_to_compact: Minimum tokens before considering compaction
        safety_margin: Extra margin to leave for response generation
    """

    strategy: CompactionStrategy = CompactionStrategy.SUMMARY
    threshold_ratio: float = 0.7  # Compact when > 70% of context used (fallback without API usage)
    target_ratio: float = 0.3  # Aim for 30% after compaction
    preserve_last: int = 6  # Keep last 6 user/assistant messages (fallback count)
    preserve_tool_results: bool = True
    max_tool_results: int = 10
    min_tokens_to_compact: int = 5000  # Don't compact tiny contexts
    safety_margin: float = 0.1  # 10% margin for response
    reserve_tokens: int = 20_000  # Headroom below context_window when API usage is known
    keep_recent_tokens: int = 20_000  # Token budget of recent turns/messages to preserve
    soft_threshold_tokens: int | None = None  # Optional absolute working-window cap
    max_tool_chars_for_summary: int = 2_000  # Per-tool-result cap when serializing for summary
    raise_on_summary_failure: bool = False  # Raise CompactionError instead of silent truncation


@dataclass
class CompactionResult:
    """Result of a compaction operation.

    Attributes:
        original_tokens: Estimated tokens before compaction
        compacted_tokens: Estimated tokens after compaction
        messages_removed: Number of messages removed/summarized
        messages_preserved: Number of messages preserved
        strategy_used: Strategy that was applied
        summary: Generated summary (if summary strategy used)
    """

    original_tokens: int
    compacted_tokens: int
    messages_removed: int
    messages_preserved: int
    strategy_used: CompactionStrategy
    summary: str | None = None


COMPACT_PROMPT = """You are tasked with compacting a coding conversation context. This is critical for maintaining an effective working memory.

**Compression Rules:**
- MUST KEEP: Error messages, working solutions, current task state, file paths
- MERGE: Similar discussions into single summary
- REMOVE: Redundant explanations, failed attempts (keep lessons learned)
- CONDENSE: Long code/file content → keep key parts, signatures, and structure only
- PRESERVE: Any information that would be needed to continue the current task

**Input Context ({token_count} tokens):**

{context}

**Output a concise summary (aim for {target_tokens} tokens) in this exact structure:**

<active_task>
[Most recent unfulfilled user request, verbatim when possible. If none, write "None."]
</active_task>

<goal>
[The user-visible goal and desired outcome.]
</goal>

<constraints_and_preferences>
- [Durable instructions, constraints, style preferences, environment assumptions.]
</constraints_and_preferences>

<completed_actions>
- [Past-tense, dated when possible: action taken, tool/file target, outcome.]
</completed_actions>

<active_state>
[Current known state of the workspace, session, services, tests, or UI.]
</active_state>

<in_progress>
- [Work started but not completed. Include exact files/commands if relevant.]
</in_progress>

<blocked>
- [Blocker, cause, attempted fixes, and what is needed to unblock.]
</blocked>

<key_decisions>
- [Decision and rationale.]
</key_decisions>

<pending_asks>
- [Questions asked of the user that remain unanswered. Mark stale if they may no longer apply.]
</pending_asks>

<relevant_files>
- [path]: [why it matters, key symbols, current state]
</relevant_files>

<remaining_work>
- [Next steps. Mark stale if inferred from older context rather than the latest user turn.]
</remaining_work>

<critical_context>
[Errors, exact command outputs, IDs, line numbers, or caveats required to continue safely.]
</critical_context>
"""


UPDATE_COMPACT_PROMPT = """You are tasked with incrementally updating an existing coding conversation summary with newly committed conversation turns.

**Update Rules:**
- Preserve all still-relevant facts, constraints, decisions, file paths, and errors from <previous_summary>.
- Merge new completed actions, state changes, and decisions from <new_context>.
- Move completed items out of <in_progress> / <remaining_work> into <completed_actions>.
- Remove superseded information and failed attempts (keep lessons learned).
- CONDENSE long code/file content → keep key parts, signatures, and structure only.

<previous_summary>
{previous_summary}
</previous_summary>

<new_context tokens="{token_count}">
{context}
</new_context>

**Output the updated concise summary (aim for {target_tokens} tokens) in this exact structure:**

<active_task>
[Most recent unfulfilled user request, verbatim when possible. If none, write "None."]
</active_task>

<goal>
[The user-visible goal and desired outcome.]
</goal>

<constraints_and_preferences>
- [Durable instructions, constraints, style preferences, environment assumptions.]
</constraints_and_preferences>

<completed_actions>
- [Past-tense, dated when possible: action taken, tool/file target, outcome.]
</completed_actions>

<active_state>
[Current known state of the workspace, session, services, tests, or UI.]
</active_state>

<in_progress>
- [Work started but not completed. Include exact files/commands if relevant.]
</in_progress>

<blocked>
- [Blocker, cause, attempted fixes, and what is needed to unblock.]
</blocked>

<key_decisions>
- [Decision and rationale.]
</key_decisions>

<pending_asks>
- [Questions asked of the user that remain unanswered. Mark stale if they may no longer apply.]
</pending_asks>

<relevant_files>
- [path]: [why it matters, key symbols, current state]
</relevant_files>

<remaining_work>
- [Next steps. Mark stale if inferred from older context rather than the latest user turn.]
</remaining_work>

<critical_context>
[Errors, exact command outputs, IDs, line numbers, or caveats required to continue safely.]
</critical_context>
"""


def resolve_model_context_window(
    model: str,
    provider_id: str | None = None,
    model_config: ModelConfig | None = None,
    base_url: str | None = None,
) -> ContextWindowResolution:
    """Resolve a model's context window along with its source confidence.

    Sources checked in priority order:
    1. User-provided ``model_config.context_window`` override (``"config"``)
    2. Runtime-calibrated limit learned from provider overflow (``"calibrated"``)
    3. Cached models.dev database with gateway ID normalization (``"database"``)
    4. Built-in ``MODEL_CONTEXT_WINDOWS`` table (``"builtin"``)
    5. Pattern-based family heuristics (``"heuristic"``)
    6. Conservative default fallback (``"default"``)
    """
    if model_config and model_config.context_window:
        return ContextWindowResolution(model_config.context_window, "config")

    effective_provider_id = provider_id or (model_config.provider_id if model_config else None)

    calibrated = get_calibrated_context_window(
        model,
        base_url=base_url,
        provider_id=effective_provider_id,
    )
    if calibrated is not None:
        return ContextWindowResolution(calibrated, "calibrated")

    gw_window, _ = get_gateway_model_metadata(model, base_url=base_url)
    if gw_window is not None:
        return ContextWindowResolution(gw_window, "gateway")

    try:
        from .models_db import lookup_context_window_from_database

        db_result = lookup_context_window_from_database(model, effective_provider_id)
        if db_result is not None:
            return ContextWindowResolution(db_result, "database")
    except ImportError:
        pass
    except Exception as e:
        logger.debug(f"Failed to get context window from database: {e}")

    builtin = match_builtin_context_window(model)
    if builtin is not None:
        return ContextWindowResolution(builtin, "builtin")

    model_lower = model.lower()
    if any(marker in model_lower for marker in _NON_CONVERSATIONAL_MARKERS):
        return ContextWindowResolution(8_192, "heuristic")

    for family, window in (
        ("gpt-6", 1_050_000),
        ("gemini", 1_048_576),
        ("gpt-5", 400_000),
        ("gpt-4", 128_000),
        ("claude", 200_000),
        ("grok", 500_000),
        ("kimi", 262_144),
        ("minimax", 204_800),
        ("deepseek", 131_072),
        ("glm", 200_000),
        ("qwen", 262_144),
        ("llama", 128_000),
        ("mistral", 262_144),
        ("mixtral", 262_144),
    ):
        if family in model_lower:
            return ContextWindowResolution(window, "heuristic")

    logger.debug(f"Unknown model '{model}', using default context window of {DEFAULT_CONTEXT_WINDOW}")
    return ContextWindowResolution(DEFAULT_CONTEXT_WINDOW, "default")


def get_model_context_window(
    model: str,
    provider_id: str | None = None,
    model_config: ModelConfig | None = None,
    base_url: str | None = None,
) -> int:
    """Get the context window size for a model."""
    return resolve_model_context_window(
        model,
        provider_id=provider_id,
        model_config=model_config,
        base_url=base_url,
    ).window


def resolve_model_output_limit(
    model: str,
    provider_id: str | None = None,
    model_config: ModelConfig | None = None,
    base_url: str | None = None,
) -> int | None:
    """Resolve the model output limit from config, gateway metadata, or the model database.

    Returns ``None`` when no source knows the model, so callers can choose
    between omitting the request cap and applying a fallback.
    """
    if model_config and model_config.output_limit and model_config.output_limit > 0:
        return model_config.output_limit

    _, gw_output = get_gateway_model_metadata(model, base_url=base_url)
    if gw_output is not None:
        return gw_output

    effective_provider_id = provider_id or (model_config.provider_id if model_config else None)
    try:
        from .models_db import lookup_output_limit_from_database

        return lookup_output_limit_from_database(model, effective_provider_id)
    except ImportError:
        return None
    except Exception as e:
        logger.debug(f"Failed to resolve output limit from database: {e}")
        return None


def get_model_output_limit(
    model: str,
    provider_id: str | None = None,
    model_config: ModelConfig | None = None,
    base_url: str | None = None,
) -> int:
    """Get the model output limit, falling back to ``DEFAULT_OUTPUT_LIMIT``.

    Prefer :func:`resolve_model_output_limit` when an unknown model should not
    silently inherit the fallback.
    """
    resolved = resolve_model_output_limit(model, provider_id, model_config, base_url=base_url)
    if resolved is not None:
        return resolved
    return DEFAULT_OUTPUT_LIMIT


def _get_tiktoken_encoding() -> Any | None:
    """Return a cached tiktoken encoding if installed, else ``None``."""
    global _TIKTOKEN_ENCODING, _TIKTOKEN_UNAVAILABLE
    if _TIKTOKEN_ENCODING is not None:
        return _TIKTOKEN_ENCODING
    if _TIKTOKEN_UNAVAILABLE:
        return None
    try:
        import tiktoken

        _TIKTOKEN_ENCODING = tiktoken.get_encoding("cl100k_base")
        return _TIKTOKEN_ENCODING
    except ImportError:
        _TIKTOKEN_UNAVAILABLE = True
        return None


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0x3000 <= code <= 0x30FF  # CJK punctuation, Hiragana, Katakana
        or 0xAC00 <= code <= 0xD7AF  # Hangul Syllables
        or 0xFF00 <= code <= 0xFFEF  # Fullwidth ASCII & punctuation
        or 0x20000 <= code <= 0x2A6DF  # CJK Extension B
    )


def estimate_string_tokens(text: str, *, use_tiktoken: bool = True) -> int:
    """Estimate token count for a single string with CJK-aware fallback.

    ASCII prose averages ~4 chars/token; CJK ideographs and fullwidth characters
    average ~1 token/char across GPT, Claude, Gemini, DeepSeek, and Qwen
    tokenizers. Naive ``len(text) // 4`` under-counts Chinese text by 3-4x when
    ``tiktoken`` is not installed.
    """
    if not text:
        return 0
    if use_tiktoken:
        enc = _get_tiktoken_encoding()
        if enc is not None:
            return len(enc.encode(text, disallowed_special=()))

    cjk_chars = 0
    other_non_ascii = 0
    for ch in text:
        if ord(ch) >= 128:
            if _is_cjk_char(ch):
                cjk_chars += 1
            else:
                other_non_ascii += 1
    ascii_chars = len(text) - cjk_chars - other_non_ascii
    return (ascii_chars // 4) + cjk_chars + (other_non_ascii + 1) // 2


def estimate_tokens(messages: list[dict[str, Any]], use_tiktoken: bool = True) -> int:
    """Estimate token count for messages.

    Args:
        messages: List of message dictionaries
        use_tiktoken: Try to use tiktoken for more accurate estimation

    Returns:
        Estimated token count
    """
    total = 0
    for msg in messages:
        # Role framing overhead (<|im_start|>role<|im_sep|>...<|im_end|>)
        total += 4

        content = msg.get("content", "")
        if isinstance(content, str):
            total += estimate_string_tokens(content, use_tiktoken=use_tiktoken)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    total += estimate_string_tokens(item["text"], use_tiktoken=use_tiktoken)

        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            total += estimate_string_tokens(reasoning, use_tiktoken=use_tiktoken)

        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict):
                    total += 8  # Structural overhead per tool call
                    name = tc.get("name", "") or tc.get("function", {}).get("name", "")
                    args = tc.get("arguments", "") or tc.get("function", {}).get("arguments", "")
                    total += estimate_string_tokens(str(name), use_tiktoken=use_tiktoken)
                    total += estimate_string_tokens(str(args), use_tiktoken=use_tiktoken)

    return total


def estimate_request_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    use_tiktoken: bool = True,
) -> int:
    """Estimate tokens for a complete model request, including tool schemas."""
    total = estimate_tokens(messages, use_tiktoken=use_tiktoken)
    if not tools:
        return total

    serialized_tools = json.dumps(tools, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return total + estimate_tokens(
        [{"role": "system", "content": serialized_tools}],
        use_tiktoken=use_tiktoken,
    )


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = [
            item["text"]
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"]
        ]
        return "\n".join(chunks)
    return ""


def _truncate_for_summary(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    half = max(max_chars // 2, 100)
    omitted = len(text) - (2 * half)
    return f"{text[:half]}\n... [{omitted} chars omitted] ...\n{text[-half:]}"


def _messages_to_text(messages: list[dict[str, Any]], *, max_tool_chars: int = 2_000) -> str:
    """Convert messages to text for compaction, truncating bulky tool outputs."""
    parts = []
    for i, msg in enumerate(messages):
        role = msg.get("role", "unknown")
        content = _extract_message_text(msg.get("content", ""))

        if content.strip():
            if role == "tool":
                tool_name = msg.get("name") or "tool"
                body = _truncate_for_summary(content, max_tool_chars)
                parts.append(f"## Message {i + 1} (tool: {tool_name})\n{body}")
            else:
                parts.append(f"## Message {i + 1} ({role})\n{content}")

        # Include tool calls (omit reasoning/thinking traces)
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                name = tc.get("name", "") or tc.get("function", {}).get("name", "")
                args = str(tc.get("arguments", "") or tc.get("function", {}).get("arguments", ""))
                if len(args) > 500:
                    args = args[:500] + "..."
                parts.append(f"[Tool call: {name}]\nArgs: {args}")

    return "\n\n".join(parts)


def _extract_previous_summary(messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
    """Split a prior compaction checkpoint message from newly added messages."""
    if not messages:
        return None, messages
    first = messages[0]
    if first.get("role") not in {"assistant", "user"} or first.get("tool_calls"):
        return None, messages
    text = _extract_message_text(first.get("content", "")).strip()
    if not text:
        return None, messages
    if any(text.startswith(marker) for marker in _COMPACTED_PREFIX_MARKERS):
        # Strip the single header line if present so the XML body stays clean.
        lines = text.split("\n", 1)
        body = lines[1].strip() if len(lines) > 1 and lines[1].strip() else text
        return body, messages[1:]
    if "<active_task>" in text and "<goal>" in text:
        return text, messages[1:]
    return None, messages


def select_turns_to_compact(
    turns: list[CanonicalTurn],
    messages: list[dict[str, Any]],
    *,
    previous_covered_turns: int,
    keep_recent_tokens: int,
    min_preserve_turns: int = 1,
) -> int:
    """Choose how many leading turns to compact while keeping a recent token budget.

    Walks backwards from the most recent committed turn and preserves complete
    turns whose combined token count stays within ``keep_recent_tokens``
    (always preserving at least ``min_preserve_turns`` when possible).
    """
    total_turns = len(turns)
    if total_turns <= min_preserve_turns:
        return previous_covered_turns

    max_coverable = total_turns - max(min_preserve_turns, 0)
    if max_coverable <= previous_covered_turns:
        return previous_covered_turns

    if keep_recent_tokens <= 0:
        return max_coverable

    kept_tokens = 0
    preserved_turns = 0
    for turn in reversed(turns):
        turn_slice = messages[turn.start_message : turn.end_message]
        turn_tokens = estimate_tokens(turn_slice)
        if preserved_turns >= min_preserve_turns and kept_tokens + turn_tokens > keep_recent_tokens:
            break
        kept_tokens += turn_tokens
        preserved_turns += 1

    covered = total_turns - preserved_turns
    return max(covered, previous_covered_turns)


class SmartCompactor:
    """Smart context compaction with dynamic thresholds.

    This compactor automatically adjusts its behavior based on the model's
    context window size, ensuring optimal use of available context while
    preventing overflow.

    Example:
        compactor = SmartCompactor(client, model="gpt-5.5")

        # Automatic threshold calculation
        print(f"Using threshold: {compactor.threshold_tokens} tokens")

        if compactor.should_compact(messages):
            result = compactor.compact(messages)
            print(f"Reduced from {result.original_tokens} to {result.compacted_tokens}")
    """

    def __init__(
        self,
        client: Any,
        model: str,
        config: CompactionConfig | None = None,
        model_config: ModelConfig | None = None,
        *,
        provider_id: str | None = None,
        base_url: str | None = None,
    ):
        """Initialize the smart compactor.

        Args:
            client: AnkaLoop LLM client for generating summaries
            model: Model name for context window detection
            config: Optional compaction configuration
            model_config: Optional ModelConfig with explicit user overrides
            provider_id: Optional provider identifier for metadata lookup
            base_url: Optional provider base URL for runtime calibration lookup
        """
        self.client = client
        self.model = model
        self.config = config or CompactionConfig()
        self._provider_id = provider_id or (model_config.provider_id if model_config else None)
        self._base_url = base_url
        self._model_config = model_config

        # Calculate dynamic thresholds
        resolution = resolve_model_context_window(
            model,
            provider_id=self._provider_id,
            model_config=model_config,
            base_url=base_url,
        )
        self.context_window = resolution.window
        self.context_window_source: ContextWindowSource = resolution.source
        self._update_thresholds()

        logger.info(
            f"SmartCompactor initialized for {model}: "
            f"context={self.context_window} ({self.context_window_source}), "
            f"threshold={self.threshold_tokens}, target={self.target_tokens}"
        )

    def _update_thresholds(self) -> None:
        """Update threshold values based on context window and config."""
        # Calculate available tokens (minus safety margin for response)
        available = int(self.context_window * (1 - self.config.safety_margin))

        # Threshold: when to trigger compaction (ratio fallback without API usage)
        self.threshold_tokens = int(available * self.config.threshold_ratio)
        if self.config.soft_threshold_tokens and self.config.soft_threshold_tokens > 0:
            self.threshold_tokens = min(self.threshold_tokens, self.config.soft_threshold_tokens)

        # Target: what to aim for after compaction
        self.target_tokens = int(available * self.config.target_ratio)

        # Ensure target is reasonable
        self.target_tokens = max(self.target_tokens, self.config.min_tokens_to_compact)

    def effective_threshold_tokens(self, *, has_api_usage: bool = False) -> int:
        """Return the compaction trigger threshold.

        When backed by provider-reported API ``usage.prompt_tokens``, use
        ``context_window - reserve_tokens`` (capped by ``soft_threshold_tokens``
        when configured) instead of the pessimistic ratio fallback.
        """
        if has_api_usage:
            reserve = min(max(self.config.reserve_tokens, 0), self.context_window // 2)
            threshold = max(self.config.min_tokens_to_compact, self.context_window - reserve)
        else:
            threshold = self.threshold_tokens
        if self.config.soft_threshold_tokens and self.config.soft_threshold_tokens > 0:
            threshold = min(threshold, self.config.soft_threshold_tokens)
        return threshold

    def should_compact(
        self,
        messages: list[dict[str, Any]],
        *,
        actual_prompt_tokens: int | None = None,
    ) -> bool:
        """Check if compaction is needed.

        Args:
            messages: Current message history
            actual_prompt_tokens: Optional provider-reported token occupancy

        Returns:
            True if compaction should be triggered
        """
        if actual_prompt_tokens is not None and actual_prompt_tokens > 0:
            if actual_prompt_tokens < self.config.min_tokens_to_compact:
                return False
            return actual_prompt_tokens > self.effective_threshold_tokens(has_api_usage=True)

        current_tokens = estimate_tokens(messages)

        # Don't compact tiny contexts
        if current_tokens < self.config.min_tokens_to_compact:
            return False

        return current_tokens > self.effective_threshold_tokens(has_api_usage=False)

    def get_token_usage(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Get detailed token usage information.

        Args:
            messages: Current message history

        Returns:
            Dictionary with usage statistics
        """
        current = estimate_tokens(messages)
        return {
            "current_tokens": current,
            "context_window": self.context_window,
            "threshold_tokens": self.threshold_tokens,
            "target_tokens": self.target_tokens,
            "usage_ratio": current / self.context_window,
            "should_compact": current > self.threshold_tokens,
            "headroom_tokens": self.context_window - current,
        }

    def compact(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], CompactionResult]:
        """Compact messages using the configured strategy.

        Args:
            messages: Messages to compact

        Returns:
            Tuple of (compacted_messages, result)
        """
        if not messages:
            return messages, CompactionResult(
                original_tokens=0,
                compacted_tokens=0,
                messages_removed=0,
                messages_preserved=0,
                strategy_used=self.config.strategy,
            )

        original_tokens = estimate_tokens(messages)

        # Find split point for preserved messages
        preserve_idx, to_compact, to_preserve = self._split_messages(messages)

        if not to_compact:
            return messages, CompactionResult(
                original_tokens=original_tokens,
                compacted_tokens=original_tokens,
                messages_removed=0,
                messages_preserved=len(messages),
                strategy_used=self.config.strategy,
            )

        # Apply compaction strategy
        strategy = self.config.strategy
        if strategy == CompactionStrategy.TRUNCATE:
            compacted, summary = self._truncate(to_compact)
        elif strategy == CompactionStrategy.SLIDING_WINDOW:
            compacted, summary = self._sliding_window(to_compact)
        elif strategy == CompactionStrategy.HYBRID:
            compacted, summary = self._hybrid(to_compact)
        else:  # SUMMARY (default)
            compacted, summary = self._summarize(to_compact)

        # Build final message list
        result_messages = compacted + to_preserve
        compacted_tokens = estimate_tokens(result_messages)

        # Emit event
        self._emit_compaction_event(
            original_tokens=original_tokens,
            compacted_tokens=compacted_tokens,
            messages_removed=len(to_compact),
            strategy=strategy,
        )

        result = CompactionResult(
            original_tokens=original_tokens,
            compacted_tokens=compacted_tokens,
            messages_removed=len(to_compact),
            messages_preserved=len(to_preserve) + len(compacted),
            strategy_used=strategy,
            summary=summary,
        )

        logger.info(
            f"Compacted context: {original_tokens} -> {compacted_tokens} tokens "
            f"({len(to_compact)} messages summarized, {len(to_preserve)} preserved)"
        )

        return result_messages, result

    def compact_checkpoint(
        self,
        messages: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], CompactionResult]:
        """Compact a committed prefix into a protocol-safe checkpoint message."""
        compacted, result = self.compact(messages)
        if not compacted:
            return compacted, result

        if len(compacted) == 1 and compacted[0].get("role") == "assistant" and not compacted[0].get("tool_calls"):
            checkpoint_context = compacted
        else:
            checkpoint_context = [
                {
                    "role": "assistant",
                    "content": (
                        "[Previous committed turns compacted]\n\n"
                        f"{_messages_to_text(compacted, max_tool_chars=self.config.max_tool_chars_for_summary)}"
                    ),
                }
            ]
        result.compacted_tokens = estimate_tokens(checkpoint_context)
        return checkpoint_context, result

    def compact_working_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        keep_recent_tokens: int | None = None,
    ) -> tuple[list[dict[str, Any]], CompactionResult]:
        """Compact a live tool-loop message list while preserving the system prompt.

        Splits at a clean message boundary (never inside an assistant tool_calls
        / tool result batch) keeping up to ``keep_recent_tokens`` of the newest
        exchanges intact so multi-step tool loops compact cleanly without
        mutating earlier tool results in place.
        """
        if len(messages) <= 2:
            tokens = estimate_tokens(messages)
            return messages, CompactionResult(
                original_tokens=tokens,
                compacted_tokens=tokens,
                messages_removed=0,
                messages_preserved=len(messages),
                strategy_used=self.config.strategy,
            )

        has_system = messages[0].get("role") == "system"
        prefix = [messages[0]] if has_system else []
        body = messages[1:] if has_system else list(messages)
        original_tokens = estimate_tokens(messages)

        # Group body into atomic protocol units so we never split a tool batch.
        units: list[list[dict[str, Any]]] = []
        idx = 0
        while idx < len(body):
            msg = body[idx]
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                end = idx + 1
                while end < len(body) and body[end].get("role") == "tool":
                    end += 1
                units.append(body[idx:end])
                idx = end
            else:
                units.append([msg])
                idx += 1

        if len(units) <= 1:
            return messages, CompactionResult(
                original_tokens=original_tokens,
                compacted_tokens=original_tokens,
                messages_removed=0,
                messages_preserved=len(messages),
                strategy_used=self.config.strategy,
            )

        budget = self.config.keep_recent_tokens if keep_recent_tokens is None else max(keep_recent_tokens, 0)
        kept_units: list[list[dict[str, Any]]] = []
        kept_tokens = 0
        for unit in reversed(units):
            unit_tokens = estimate_tokens(unit)
            if kept_units and kept_tokens + unit_tokens > budget:
                break
            kept_units.insert(0, unit)
            kept_tokens += unit_tokens

        cut_units = len(units) - len(kept_units)
        if cut_units <= 0:
            # Always compact at least the oldest unit when invoked explicitly.
            cut_units = 1
            kept_units = units[1:]

        to_compact = [m for unit in units[:cut_units] for m in unit]
        to_preserve = [m for unit in kept_units for m in unit]

        compacted, summary = self._summarize(to_compact)
        result_messages = prefix + compacted + to_preserve
        compacted_tokens = estimate_tokens(result_messages)

        self._emit_compaction_event(
            original_tokens=original_tokens,
            compacted_tokens=compacted_tokens,
            messages_removed=len(to_compact),
            strategy=CompactionStrategy.SUMMARY,
        )
        return result_messages, CompactionResult(
            original_tokens=original_tokens,
            compacted_tokens=compacted_tokens,
            messages_removed=len(to_compact),
            messages_preserved=len(result_messages),
            strategy_used=CompactionStrategy.SUMMARY,
            summary=summary,
        )

    def _split_messages(self, messages: list[dict[str, Any]]) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
        """Split messages into to_compact and to_preserve.

        Args:
            messages: All messages

        Returns:
            Tuple of (split_index, to_compact, to_preserve)
        """
        # Find split point - preserve last N user/assistant messages
        preserve_idx = len(messages)
        user_assistant_count = 0

        for i in range(len(messages) - 1, -1, -1):
            role = messages[i].get("role")
            if role in ("user", "assistant"):
                user_assistant_count += 1
                if user_assistant_count >= self.config.preserve_last:
                    preserve_idx = i
                    break

        # Also preserve recent tool results if configured
        if self.config.preserve_tool_results:
            tool_count = 0
            for i in range(preserve_idx - 1, -1, -1):
                if messages[i].get("role") == "tool":
                    tool_count += 1
                    if tool_count <= self.config.max_tool_results:
                        preserve_idx = i
                    else:
                        break

        to_compact = messages[:preserve_idx]
        to_preserve = messages[preserve_idx:]

        return preserve_idx, to_compact, to_preserve

    def _summarize(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
        """Summarize old messages using LLM, incrementally updating prior summaries.

        Args:
            messages: Messages to summarize

        Returns:
            Tuple of (compacted_messages, summary_text)
        """
        summary_max_tokens = min(8192, max(2048, self.target_tokens))
        if self.context_window > 0:
            summary_max_tokens = min(summary_max_tokens, max(512, self.context_window // 4))

        # Bound the serialized summary input so reactive overflow recovery on a
        # newly calibrated small-window model cannot itself overflow the window.
        summary_input_budget = (
            max(1024, int(self.context_window * 0.75) - summary_max_tokens) if self.context_window > 0 else 0
        )

        def _fit_summary_text(text: str, budget: int | None = None) -> str:
            cap = summary_input_budget if budget is None else budget
            if cap <= 0:
                return text
            est = estimate_string_tokens(text)
            if est <= cap:
                return text
            # Keep head and recent tail proportionally to the budget.
            ratio = cap / max(est, 1)
            max_chars = max(512, int(len(text) * ratio * 0.9))
            return _truncate_for_summary(text, max_chars)

        previous_summary, fresh_messages = _extract_previous_summary(messages)
        if previous_summary and fresh_messages:
            prev_budget = max(512, summary_input_budget // 3) if summary_input_budget > 0 else 0
            fresh_budget = max(512, summary_input_budget - prev_budget) if summary_input_budget > 0 else 0
            context_text = _fit_summary_text(
                _messages_to_text(
                    fresh_messages,
                    max_tool_chars=self.config.max_tool_chars_for_summary,
                ),
                budget=fresh_budget,
            )
            token_count = estimate_tokens(fresh_messages)
            prompt = UPDATE_COMPACT_PROMPT.format(
                previous_summary=_fit_summary_text(previous_summary, budget=prev_budget),
                token_count=token_count,
                context=context_text,
                target_tokens=self.target_tokens,
            )
        else:
            context_text = _fit_summary_text(
                _messages_to_text(
                    messages,
                    max_tool_chars=self.config.max_tool_chars_for_summary,
                )
            )
            token_count = estimate_tokens(messages)
            prompt = COMPACT_PROMPT.format(
                token_count=token_count,
                context=context_text,
                target_tokens=self.target_tokens,
            )

        chat_kwargs: dict[str, Any] = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant that compacts conversation context for coding tasks.",
                },
                {"role": "user", "content": prompt},
            ],
            "max_tokens": summary_max_tokens,
            "temperature": 0.3,  # Lower temperature for consistent summaries
            "cache_retention": "none",  # One-off summary should not pay cache-write cost
        }

        try:
            try:
                resp = self.client.chat(**chat_kwargs)
            except TypeError as exc:
                if "cache_retention" not in str(exc):
                    raise
                chat_kwargs.pop("cache_retention", None)
                resp = self.client.chat(**chat_kwargs)

            tool_calls = getattr(resp, "tool_calls", None)
            if isinstance(tool_calls, list) and tool_calls:
                raise CompactionError("Compaction model attempted tool calls instead of summarizing")

            stop_reason = getattr(resp, "stop_reason", None)
            if isinstance(stop_reason, str) and stop_reason.strip().lower() in _SUMMARY_TRUNCATING_STOP_REASONS:
                raise CompactionError(f"Compaction summary was truncated (stop_reason={stop_reason})")

            summary = (resp.content or "").strip() if isinstance(getattr(resp, "content", None), str) else ""
            if not summary:
                raise CompactionError("Compaction model returned an empty summary")
        except Exception as e:
            if self.config.raise_on_summary_failure:
                if isinstance(e, CompactionError):
                    raise
                raise CompactionError(f"LLM summarization failed: {e}") from e
            logger.warning(f"LLM summarization failed: {e}, falling back to truncation")
            return self._truncate(messages)

        compacted = [
            {
                "role": "assistant",
                "content": f"[Previous context compacted - {len(messages)} messages summarized]\n\n{summary}",
            }
        ]
        return compacted, summary

    def _truncate(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
        """Simple truncation strategy.

        Args:
            messages: Messages to truncate

        Returns:
            Tuple of (truncated_messages, summary_text)
        """
        # Keep first and last few messages
        if len(messages) <= 4:
            return messages, ""

        first = messages[:2]
        last = messages[-2:]
        removed_count = len(messages) - 4

        summary = f"[... {removed_count} messages truncated ...]"
        result = first + [{"role": "assistant", "content": summary}] + last

        return result, summary

    def _sliding_window(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
        """Sliding window strategy - keep most recent messages.

        Args:
            messages: Messages to process

        Returns:
            Tuple of (windowed_messages, summary_text)
        """
        # Calculate how many messages to keep
        target = self.target_tokens
        kept: list[dict[str, Any]] = []
        total_tokens = 0
        message_tokens = self._estimate_message_tokens(messages)

        for msg, msg_tokens in zip(reversed(messages), reversed(message_tokens), strict=False):
            if total_tokens + msg_tokens > target:
                break
            kept.insert(0, msg)
            total_tokens += msg_tokens

        removed_count = len(messages) - len(kept)
        if removed_count > 0:
            summary = f"[... {removed_count} older messages removed ...]"
            kept.insert(0, {"role": "assistant", "content": summary})
        else:
            summary = ""

        return kept, summary

    def _hybrid(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
        """Hybrid strategy - sliding window with summary of removed content.

        Args:
            messages: Messages to process

        Returns:
            Tuple of (compacted_messages, summary_text)
        """
        # First apply sliding window to get recent messages
        target = self.target_tokens // 2  # Leave room for summary
        kept: list[dict[str, Any]] = []
        total_tokens = 0
        message_tokens = self._estimate_message_tokens(messages)

        for msg, msg_tokens in zip(reversed(messages), reversed(message_tokens), strict=False):
            if total_tokens + msg_tokens > target:
                break
            kept.insert(0, msg)
            total_tokens += msg_tokens

        removed = messages[: len(messages) - len(kept)]

        if not removed:
            return kept, ""

        # Summarize removed messages
        try:
            context = _messages_to_text(removed)
            resp = self.client.chat(
                messages=[
                    {"role": "system", "content": "Summarize this conversation context in 2-3 paragraphs."},
                    {"role": "user", "content": context[:10000]},  # Limit input
                ],
                max_tokens=500,
                temperature=0.3,
            )
            summary = resp.content or ""
        except Exception:
            summary = f"[{len(removed)} older messages summarized]"

        result = [{"role": "assistant", "content": f"[Earlier context summary]\n{summary}"}] + kept
        return result, summary

    def _estimate_message_tokens(self, messages: list[dict[str, Any]]) -> list[int]:
        """Estimate token count for each message once."""
        return [estimate_tokens([msg]) for msg in messages]

    def _emit_compaction_event(
        self,
        original_tokens: int,
        compacted_tokens: int,
        messages_removed: int,
        strategy: CompactionStrategy,
    ) -> None:
        """Emit compaction event to event bus."""
        try:
            from .event_bus import Event, EventType, get_event_bus

            event = Event(
                type=EventType.CONTEXT_COMPACTED,
                source="compactor",
                data={
                    "original_tokens": original_tokens,
                    "compacted_tokens": compacted_tokens,
                    "messages_removed": messages_removed,
                    "strategy": strategy.value,
                    "model": self.model,
                    "context_window": self.context_window,
                    "threshold_tokens": self.threshold_tokens,
                },
            )
            get_event_bus().emit_sync(event)
        except Exception:
            pass  # Don't fail compaction if event emission fails


# Backward compatibility alias
Compactor = SmartCompactor


def create_compactor(
    client: Any,
    model: str,
    strategy: str = "summary",
    threshold_ratio: float = 0.7,
    target_ratio: float = 0.3,
    model_config: ModelConfig | None = None,
) -> SmartCompactor:
    """Create a smart compactor with custom settings.

    Args:
        client: AnkaLoop LLM client
        model: Model name
        strategy: Compaction strategy ("summary", "truncate", "sliding_window", "hybrid")
        threshold_ratio: When to trigger compaction (ratio of context window)
        target_ratio: Target size after compaction
        model_config: Optional ModelConfig with explicit user overrides

    Returns:
        Configured SmartCompactor instance
    """
    strategy_enum = {
        "summary": CompactionStrategy.SUMMARY,
        "truncate": CompactionStrategy.TRUNCATE,
        "sliding_window": CompactionStrategy.SLIDING_WINDOW,
        "hybrid": CompactionStrategy.HYBRID,
    }.get(strategy, CompactionStrategy.SUMMARY)

    config = CompactionConfig(
        strategy=strategy_enum,
        threshold_ratio=threshold_ratio,
        target_ratio=target_ratio,
    )

    return SmartCompactor(client, model, config, model_config=model_config)
