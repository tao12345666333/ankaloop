"""Provider/tool execution loop orchestration."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.status import Status

from .compaction import (
    CompactionConfig,
    estimate_request_tokens,
    get_model_context_window,
    resolve_model_context_window,
)
from .config import AnkaloopConfig
from .content import content_text
from .hooks import HookDecision
from .llm import ContextOverflowError, ProviderError, is_silent_context_overflow
from .tool_execution import (
    ToolCallProtocolError,
    ToolCapability,
    ToolExecutionContext,
    ToolExecutor,
    normalize_tool_calls,
)
from .tool_journal import canonical_args_hash, classify_recovery_mode
from .tracing import record_error, record_tool_denied, record_tool_result, set_attributes, tool_span
from .tracing import semconv as sc
from .ui import LiveUI

if TYPE_CHECKING:
    from .agent import Agent
logger = logging.getLogger(__name__)

# Stop reasons meaning the provider cut the answer off. any-llm normalizes
# provider-specific reasons to OpenAI-style "length"; the rest arrive raw from
# gateways or from the Responses API status field.
TRUNCATING_STOP_REASONS = frozenset(
    {"length", "max_tokens", "max_output_tokens", "incomplete", "model_context_window_exceeded"}
)

# Bound on continuation requests for one truncated final answer before the
# turn accepts (and marks) the partial text.
MAX_ANSWER_CONTINUATIONS = 3

# User-role instruction appended after a truncated partial answer so the model
# resumes it instead of restarting.
ANSWER_CONTINUATION_PROMPT = (
    "Your previous answer was cut off by the output token limit. "
    "Continue exactly where you stopped: no repetition, no preamble, no apology."
)


class ToolLoop:
    """Own provider rounds, tool execution, hooks, deltas, and usage accounting."""

    def __init__(self, agent: Agent) -> None:
        self._agent = agent

    def _activate_mcp_tools(
        self,
        tool_result: Any,
        *,
        tools: list[dict[str, Any]],
        exposed_tools: set[str],
        executor: ToolExecutor,
        capability: ToolCapability,
    ) -> None:
        """Add MCP tools discovered by search_mcp_tools to the live request."""
        metadata = getattr(tool_result, "metadata", None)
        if not isinstance(metadata, dict):
            return
        activated = metadata.get("activated_mcp_tools")
        if not isinstance(activated, list) or not activated:
            return

        existing = {str(tool.get("function", {}).get("name", "")) for tool in tools}
        added: list[str] = []
        for item in activated:
            if not isinstance(item, dict):
                continue
            alias = item.get("name")
            spec = item.get("spec")
            server = item.get("server")
            inner_name = item.get("tool")
            if not isinstance(alias, str) or not alias or not isinstance(spec, dict):
                continue
            if not isinstance(server, str) or not isinstance(inner_name, str):
                continue
            if not capability.allows(alias):
                continue
            if alias not in existing:
                tools.append(spec)
                exposed_tools.add(alias)
                existing.add(alias)
                added.append(alias)
            executor.mcp_registry[alias] = (server, inner_name)
            if isinstance(getattr(self._agent, "_pinned_tool_names", None), set):
                self._agent._pinned_tool_names.add(alias)
        if added:
            tools.sort(key=lambda spec: str(spec.get("function", {}).get("name", "")))
            self._agent._emit_event(
                "context.tools_activated",
                {"tools": sorted(added)},
            )

    async def run(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_registry: dict[str, Any],
        stream: bool,
        status: Status,
        work_dir: Path | None = None,
        *,
        cfg: AnkaloopConfig | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Run chat with tools and enhanced tracking."""
        cfg = cfg or self._agent._resolve_turn_config()

        # Use new LLM client abstraction
        from .llm import create_llm_client

        llm_client = create_llm_client(cfg.chat)
        self._agent._attach_context_overflow_observer(llm_client)

        # Override the chat function to add our tracking
        try:
            result = await self._agent._enhanced_chat_with_tools(
                llm_client=llm_client,
                messages=messages,
                tools=tools,
                tool_registry=tool_registry,
                stream=stream,
                status=status,
                work_dir=work_dir,
                return_message_delta=True,
                cfg=cfg,
            )
        except BaseException:
            # The provider request that carried steered instructions failed
            # before any response: put them back so the caller's retry (or the
            # next turn) delivers them instead of losing them.
            self._agent._requeue_inflight_steers()
            raise
        finally:
            # The client is recreated every turn, and callers typically run each
            # turn on its own event loop (asyncio.run per prompt). Close it here,
            # on the loop that served its requests: if GC closes it later, the
            # provider SDK schedules transport cleanup on whatever loop is then
            # running and fails with "Event loop is closed".
            await llm_client.aclose()
        assert isinstance(result, tuple)
        return result

    async def enhanced_chat_with_tools(
        self,
        llm_client,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_registry: dict[str, Any],
        stream: bool,
        status: Status,
        work_dir: Path | None = None,
        max_steps: int | None = None,
        *,
        return_message_delta: bool = False,
        cfg: AnkaloopConfig | None = None,
    ) -> str | tuple[str, list[dict[str, Any]]]:
        """Enhanced version of _chat_with_tools with better tracking."""
        max_steps = max_steps or self._agent.max_steps

        # Reset per-request counters at the start of each request
        self._agent.current_request_tool_calls = 0
        self._agent.current_request_llm_calls = 0
        self._agent.current_turn_reasoning_parts = []

        # Create a working copy of messages
        messages = [dict(message) for message in messages]
        message_delta: list[dict[str, Any]] = []

        def append_canonical(message: dict[str, Any]) -> None:
            messages.append(message)
            message_delta.append(deepcopy(message))

        def assistant_history_message(
            resp: Any,
            *,
            tool_calls: list[dict[str, Any]] | None = None,
        ) -> dict[str, Any]:
            """Build the assistant message to persist in session history.

            The response's reasoning trace is stored as ``reasoning_content``
            only when the provider opted in via ``requires_reasoning_echo``:
            providers that mandate the echo (e.g. Reflection rejects the next
            request with HTTP 400 otherwise) get it replayed from history,
            while everywhere else the trace is dropped instead of inflating
            prompt tokens on every later turn.
            """
            message: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
            thinking = getattr(resp, "thinking", None)
            if reasoning_echo and thinking:
                message["reasoning_content"] = thinking
            if tool_calls:
                message["tool_calls"] = tool_calls
            return message

        def completed(text: str) -> str | tuple[str, list[dict[str, Any]]]:
            if return_message_delta:
                return text, message_delta
            return text

        answer_continuations = 0
        partial_answer_parts: list[str] = []

        def normalized_stop_reason(resp: Any) -> str | None:
            reason = getattr(resp, "stop_reason", None)
            if not isinstance(reason, str) or not reason.strip():
                return None
            return reason.strip().lower()

        def apply_truncation_notice(text: str, stop_reason: str | None) -> str:
            """Mark an answer the provider cut off so it is not reported as a clean success."""
            if stop_reason not in TRUNCATING_STOP_REASONS:
                return text
            logger.warning(
                "Final answer truncated by the provider (finish_reason=%s) after %d continuation(s)",
                stop_reason,
                answer_continuations,
            )
            self._agent.console.print(
                f"[yellow]Response truncated by the provider's output limit "
                f"(finish_reason={stop_reason}); the answer is incomplete[/yellow]"
            )
            self._agent._emit_event(
                "message.truncated",
                {
                    "stop_reason": stop_reason,
                    "continuations": answer_continuations,
                    "content_length": len(text),
                },
            )
            return (
                f"{text}\n\n[Response truncated: the provider stopped with "
                f"finish_reason={stop_reason}; the answer is incomplete. "
                f"Ask the agent to continue.]"
            )

        cfg = cfg or self._agent._resolve_turn_config()
        model_config = cfg.chat.model_config if cfg.chat else None
        reasoning_as_content = bool(cfg.chat and cfg.chat.reasoning_as_content)
        reasoning_echo = bool(cfg.chat and cfg.chat.requires_reasoning_echo)

        def _record_step_reasoning(resp) -> None:
            """Accumulate reasoning separated from content for the turn result."""
            thinking = getattr(resp, "thinking", None)
            if thinking and not reasoning_as_content:
                self._agent.current_turn_reasoning_parts.append(thinking)

        model = getattr(llm_client, "model", None) or self._agent._resolve_model_name(cfg)
        workspace_root = (work_dir or Path.cwd()).resolve()
        exposed_tools = {name for tool in tools if (name := tool.get("function", {}).get("name"))}
        capability = ToolCapability.from_spec(
            self._agent.agent_spec.tools,
            self._agent.agent_spec.exclude_tools,
            self._agent.agent_spec.can_delegate,
        )
        executor = ToolExecutor(
            context=ToolExecutionContext(
                session_id=self._agent.session_id,
                workspace_root=workspace_root,
                turn_id=str(self._agent.execution_context.get("turn_id", "direct")),
            ),
            capability=capability,
            exposed_tools=exposed_tools,
            registry=self._agent.services.tool_registry,
            mcp_registry=tool_registry,
            config=cfg,
            task_manager=self._agent._task_manager,
            mcp_lister=getattr(self._agent, "_list_mcp_tools", None),
        )
        build_cfg_fn = getattr(self._agent, "_build_compaction_config", None)
        compaction_config = (
            build_cfg_fn(cfg)
            if callable(build_cfg_fn) and isinstance(build_cfg_fn(cfg), CompactionConfig)
            else CompactionConfig()
        )
        provider_id = cfg.chat.api_type if cfg.chat else None
        base_url = getattr(llm_client, "_base_url", None) or (cfg.chat.base_url if cfg.chat else None)

        def _current_context_window() -> tuple[int, bool]:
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
            if window != resolution.window:
                return window, True
            return resolution.window, resolution.is_authoritative

        def _live_tokens(msgs: list[dict[str, Any]], tool_specs: list[dict[str, Any]] | None) -> tuple[int, bool]:
            live_fn = getattr(self._agent, "_estimate_live_context_tokens", None)
            if callable(live_fn):
                res = live_fn(msgs, tool_specs)
                if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], int):
                    return res[0], bool(res[1])
            return estimate_request_tokens(msgs, tool_specs), False

        def _mid_loop_threshold(window: int, *, has_api_usage: bool) -> int:
            if has_api_usage:
                reserve = min(max(compaction_config.reserve_tokens, 0), window // 2)
                threshold = max(compaction_config.min_tokens_to_compact, window - reserve)
            else:
                available = int(window * (1 - compaction_config.safety_margin))
                threshold = int(available * compaction_config.threshold_ratio)
            if compaction_config.soft_threshold_tokens and compaction_config.soft_threshold_tokens > 0:
                threshold = min(threshold, compaction_config.soft_threshold_tokens)
            return threshold

        async def _compact_working_in_loop(
            current_messages: list[dict[str, Any]],
            *,
            keep_recent: int,
            forced: bool,
        ) -> tuple[list[dict[str, Any]], bool]:
            compactor_factory = getattr(self._agent, "_smart_compactor", None)
            if not callable(compactor_factory):
                return current_messages, False
            compactor = compactor_factory(
                llm_client,
                model,
                config=compaction_config,
                model_config=model_config,
                provider_id=provider_id,
                base_url=base_url,
            )
            compact_fn = getattr(compactor, "compact_working_messages", None)
            if not callable(compact_fn):
                return current_messages, False
            status.update(f"[bold]Agent {self._agent.name}[/bold] compacting mid-turn context...")
            new_messages, compact_result = await asyncio.to_thread(
                compact_fn,
                current_messages,
                keep_recent_tokens=keep_recent,
            )
            if (
                compact_result.messages_removed <= 0
                or compact_result.compacted_tokens >= compact_result.original_tokens
            ):
                return current_messages, False
            reset_fn = getattr(self._agent, "reset_cache_baseline", None)
            if callable(reset_fn):
                reset_fn()
            self._agent._emit_event(
                "context.compacted",
                {
                    "input_tokens": compact_result.original_tokens,
                    "output_tokens": compact_result.compacted_tokens,
                    "mid_turn": True,
                    "forced": forced,
                },
            )
            return new_messages, True

        def _record_usage(response: Any, est_tokens: int, window: int) -> None:
            try:
                self._agent._record_llm_usage(response, est_tokens, window, model=model)
            except TypeError:
                self._agent._record_llm_usage(response, est_tokens, window)

        context_window, window_authoritative = _current_context_window()
        overflow_recovery_attempted = False

        for step in range(max_steps):
            self._agent.step_count = step + 1
            status.update(
                f"[bold]Agent {self._agent.name}[/bold] - LLM Call {self._agent.current_request_llm_calls + 1}"
            )

            # Define stream callbacks if streaming is enabled. Reasoning travels
            # on its own event type so consumers can tell it apart from the answer.
            stream_callback = None
            reasoning_callback = None
            if stream:

                def _stream_callback(chunk: str):
                    self._agent._emit_event("message.chunk", {"content": chunk})

                def _reasoning_callback(chunk: str):
                    self._agent._emit_event("message.reasoning", {"content": chunk})

                stream_callback = _stream_callback
                reasoning_callback = _reasoning_callback

            context_window, window_authoritative = _current_context_window()

            # A tool batch has finished and the next provider request has not
            # started, so new instructions can join the conversation safely.
            # While a truncated answer is being continued, the buffered chunks
            # were generated before any steer that arrived during them: keep
            # the instruction queued so canonical history stays in order.
            steered_this_step: list[Any] = []
            if not partial_answer_parts:
                for steer_message in self._agent._drain_steers():
                    append_canonical(steer_message)
                    steered_this_step.append(steer_message["content"])
                self._agent._mark_steers_inflight(steered_this_step)

            # Keep history strictly append-only during normal tool steps so
            # provider prompt caches stay warm. Only compact proactively when
            # live occupancy actually crosses the compaction threshold.
            if step > 0:
                live_tokens, has_api_usage = _live_tokens(messages, tools)
                threshold = _mid_loop_threshold(context_window, has_api_usage=has_api_usage)
                if live_tokens > threshold and live_tokens >= compaction_config.min_tokens_to_compact:
                    messages, _compacted = await _compact_working_in_loop(
                        messages,
                        keep_recent=compaction_config.keep_recent_tokens,
                        forced=False,
                    )

            estimated_input_tokens = estimate_request_tokens(messages, tools)

            def _prepare_outbound_messages(
                request_messages: list[dict[str, Any]],
            ) -> list[dict[str, Any]]:
                if not reasoning_echo:
                    return request_messages
                prepared: list[dict[str, Any]] = []
                for msg in request_messages:
                    if msg.get("role") == "assistant" and not str(msg.get("reasoning_content") or "").strip():
                        patched = dict(msg)
                        content_str = content_text(msg.get("content"))
                        patched["reasoning_content"] = (
                            "[Compacted summary of earlier conversation turns.]"
                            if content_str.startswith("[Previous ")
                            else "[Earlier assistant response.]"
                        )
                        prepared.append(patched)
                    else:
                        prepared.append(msg)
                return prepared

            async def _invoke_llm(
                request_messages: list[dict[str, Any]],
                *,
                s_cb: Any = stream_callback,
                r_cb: Any = reasoning_callback,
            ) -> Any:
                return await self._agent._call_llm(
                    llm_client,
                    messages=_prepare_outbound_messages(request_messages),
                    tools=tools,
                    stream_callback=s_cb,
                    reasoning_callback=r_cb,
                    cfg=cfg.chat,
                    prompt_cache_key=self._agent.session_id,
                )

            try:
                resp = await _invoke_llm(messages)
            except ContextOverflowError as overflow_err:
                if overflow_err.partial_output or overflow_recovery_attempted or step == 0:
                    raise
                overflow_recovery_attempted = True
                context_window, window_authoritative = _current_context_window()
                logger.warning(
                    "Mid-turn context overflow (%s); attempting single compact-and-retry recovery",
                    overflow_err,
                )
                compacted_messages, did_compact = await _compact_working_in_loop(
                    messages,
                    keep_recent=max(0, compaction_config.keep_recent_tokens // 2),
                    forced=True,
                )
                if did_compact:
                    messages = compacted_messages
                else:
                    # Last-resort emergency trim if a single huge tool result
                    # cannot be split into compactable units.
                    emergency_budget = max(1024, int(context_window * 0.7))
                    trimmed = self._agent._fit_tool_context(messages, tools, emergency_budget)
                    if estimate_request_tokens(trimmed, tools) >= estimated_input_tokens:
                        raise
                    messages = trimmed
                    reset_fn = getattr(self._agent, "reset_cache_baseline", None)
                    if callable(reset_fn):
                        reset_fn()
                self._agent._emit_event(
                    "context.overflow_recovered",
                    {
                        "scope": "tool_loop",
                        "step": self._agent.step_count,
                        "context_window": context_window,
                        "reported_context_window": overflow_err.reported_context_window,
                    },
                )
                estimated_input_tokens = estimate_request_tokens(messages, tools)
                try:
                    resp = await _invoke_llm(messages)
                except ContextOverflowError:
                    logger.error("Mid-turn context overflow recovery failed after one compact-and-retry attempt")
                    raise
            except Exception as call_error:
                if isinstance(call_error, ProviderError) and call_error.partial_output:
                    raise
                if not self._agent._is_tool_call_pairing_error(call_error):
                    raise
                logger.warning(
                    "Provider rejected tool-call history (%s); repairing pairing and retrying once",
                    call_error,
                )
                messages = self._agent._repair_tool_call_pairing(messages)
                estimated_input_tokens = estimate_request_tokens(messages, tools)
                resp = await _invoke_llm(messages)

            # The provider answered this request: its steered instructions
            # reached the model and belong to the turn.
            for content in steered_this_step:
                self._agent._emit_event("message.steered", {"content": content_text(content)})
            self._agent._clear_inflight_steers()

            # Detect silent context overflow (provider returned HTTP 200 with
            # prompt_tokens > context_window or empty truncated response at cap).
            if (
                not overflow_recovery_attempted
                and step > 0
                and is_silent_context_overflow(resp, context_window, authoritative_window=window_authoritative)
            ):
                overflow_recovery_attempted = True
                logger.warning("Silent context overflow detected; compacting mid-turn and retrying once")
                compacted_messages, did_compact = await _compact_working_in_loop(
                    messages,
                    keep_recent=max(0, compaction_config.keep_recent_tokens // 2),
                    forced=True,
                )
                if did_compact:
                    messages = compacted_messages
                    self._agent._emit_event(
                        "context.overflow_recovered",
                        {
                            "scope": "tool_loop_silent",
                            "step": self._agent.step_count,
                            "context_window": context_window,
                        },
                    )
                    estimated_input_tokens = estimate_request_tokens(messages, tools)
                    resp = await _invoke_llm(messages)

            _record_usage(resp, estimated_input_tokens, context_window)
            _record_step_reasoning(resp)

            if resp.tool_calls:
                if partial_answer_parts:
                    # A truncated answer being continued produced tool calls
                    # instead of more text; keep the earlier chunks attached to
                    # this assistant message so history stays complete.
                    resp = replace(resp, content="".join(partial_answer_parts) + (resp.content or ""))
                    partial_answer_parts.clear()
                try:
                    tool_calls = normalize_tool_calls(resp.tool_calls)
                except ToolCallProtocolError as protocol_error:
                    if protocol_error.tool_calls is None:
                        raise
                    logger.warning(
                        "Provider returned malformed tool calls (%s); synthesizing tool results",
                        protocol_error,
                    )
                    tool_calls = normalize_tool_calls(protocol_error.tool_calls)
                status.update(f"[bold]Agent {self._agent.name}[/bold] - Executing {len(tool_calls)} tool(s)...")

                # Check if any tool should be limited before processing
                limited_tools = []
                for tc in tool_calls:
                    tool_name = tc.name
                    if self._agent._should_limit_tool_calls(tool_name, cfg):
                        limited_tools.append(tool_name)

                if limited_tools:
                    status.update(
                        f"[bold]Agent {self._agent.name}[/bold] - Tools {limited_tools} limited, forcing response..."
                    )
                    self._agent.console.print(f"[yellow]Tools {limited_tools} limited, forcing response[/yellow]")
                    # The turn ends on a forced answer; without an event the
                    # harness's own limit looks like a normal completion.
                    self._agent._emit_event(
                        "tool.call_limited",
                        {"tools": limited_tools, "step": self._agent.step_count},
                    )
                    append_canonical(
                        assistant_history_message(
                            resp,
                            tool_calls=[
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.raw_arguments,
                                    },
                                }
                                | ({"extra_content": tc.extra_content} if tc.extra_content else {})
                                for tc in tool_calls
                            ],
                        )
                    )
                    for tc in tool_calls:
                        append_canonical(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "content": (
                                    "Tool call limited: further calls to this tool are not allowed in this request"
                                ),
                            }
                        )
                    # Add system message to force response
                    messages.append(
                        {
                            "role": "system",
                            "content": f"You have already called the following tools too many times: {', '.join(limited_tools)}. Please analyze the information you have and provide your response without calling these tools again.",
                        }
                    )
                    # Instructions queued during this step join the forced final
                    # request: this branch ends the turn, so a steer left in the
                    # queue would never meet another LLM request.
                    forced_steers: list[Any] = []
                    for steer_message in self._agent._drain_steers():
                        append_canonical(steer_message)
                        forced_steers.append(steer_message["content"])
                    self._agent._mark_steers_inflight(forced_steers)
                    # Get a final response from the LLM with the current messages
                    try:
                        estimated_input_tokens = estimate_request_tokens(messages)
                        final_resp = await self._agent._call_llm(
                            llm_client,
                            messages=messages,
                            cfg=cfg.chat,
                            prompt_cache_key=self._agent.session_id,
                        )
                        for content in forced_steers:
                            self._agent._emit_event("message.steered", {"content": content_text(content)})
                        self._agent._clear_inflight_steers()
                        _record_usage(final_resp, estimated_input_tokens, context_window)
                        _record_step_reasoning(final_resp)
                        final_text = apply_truncation_notice(
                            final_resp.content or "",
                            normalized_stop_reason(final_resp),
                        )
                        # Persist the forced final reply (with its reasoning
                        # trace) so the turn ends on a committed assistant
                        # message, like the normal completion path below.
                        append_canonical(assistant_history_message(final_resp))
                        status.update(f"[bold]Agent {self._agent.name}[/bold] - ✅ Complete")
                        return completed(final_text)
                    except Exception as e:
                        status.update(f"[bold]Agent {self._agent.name}[/bold] - ⚠️ Error getting final response")
                        if isinstance(e, ProviderError):
                            raise
                        raise self._agent._agent_execution_error(f"Could not get final response: {e}") from e

                append_canonical(
                    assistant_history_message(
                        resp,
                        tool_calls=[
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.raw_arguments,
                                },
                            }
                            | ({"extra_content": tc.extra_content} if tc.extra_content else {})
                            for tc in tool_calls
                        ],
                    )
                )

                # Process tool calls with Live UI
                with LiveUI() as live_ui:
                    for tc in tool_calls:
                        tool_name = tc.name
                        tool_id = tc.id
                        with tool_span(
                            tool_name,
                            tool_call_id=tool_id,
                            step=self._agent.step_count,
                            arguments=tc.arguments,
                        ) as span:
                            if tc.argument_error:
                                tool_result_text = f"Tool argument error: {tc.argument_error}"
                                record_tool_denied(span, sc.DENIED_BY_ARGUMENTS, tc.argument_error)
                                block = live_ui.add_tool(tool_name, {})
                                live_ui.finish_tool(block, success=False, result=tool_result_text)
                                append_canonical(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tool_id,
                                        "name": tool_name,
                                        "content": tool_result_text,
                                    }
                                )
                                continue
                            assert tc.arguments is not None
                            args = tc.arguments

                            if tool_name not in exposed_tools or not capability.allows(tool_name):
                                tool_result_text = f"Tool permission denied: '{tool_name}' is not authorized"
                                record_tool_denied(span, sc.DENIED_BY_CAPABILITY, tool_result_text)
                                block = live_ui.add_tool(tool_name, args)
                                live_ui.finish_tool(block, success=False, result=tool_result_text)
                                self._agent._emit_event(
                                    "tool.call_denied",
                                    {
                                        "tool_name": tool_name,
                                        "tool_id": tool_id,
                                        "reason": tool_result_text,
                                    },
                                )
                                append_canonical(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tool_id,
                                        "name": tool_name,
                                        "content": tool_result_text,
                                    }
                                )
                                continue

                            # Hooks must inspect the same canonical arguments that
                            # execution will use. For example, grep's common
                            # ``path`` near-miss becomes ``paths`` here.
                            args = executor.prepare_model_arguments(tool_name, args)

                            # Run PreToolUse hooks
                            pre_hook_output = await self._agent._run_pre_tool_use_hooks(
                                session_id=self._agent.session_id,
                                tool_name=tool_name,
                                tool_input=args,
                                tool_use_id=tool_id,
                                project_dir=workspace_root,
                            )

                            # Check hook decision
                            if pre_hook_output.decision == HookDecision.DENY:
                                # Tool execution denied by hook
                                tool_result_text = (
                                    f"Tool denied by hook: {pre_hook_output.decision_reason or 'No reason given'}"
                                )
                                record_tool_denied(span, sc.DENIED_BY_HOOK, pre_hook_output.decision_reason)
                                block = live_ui.add_tool(tool_name, args)
                                live_ui.finish_tool(block, success=False, result=tool_result_text)
                                append_canonical(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tool_id,
                                        "name": tool_name,
                                        "content": tool_result_text,
                                    }
                                )
                                continue

                            # Apply any input updates from hooks
                            if pre_hook_output.updated_input:
                                args = {**args, **pre_hook_output.updated_input}

                            # Record tool call
                            tool_call_record = {
                                "step": self._agent.step_count,
                                "tool": tool_name,
                                "args": tc.raw_arguments,
                                "timestamp": datetime.now().isoformat(),
                            }
                            self._agent.tool_calls_history.append(tool_call_record)
                            self._agent.current_conversation_tool_calls.append(tool_call_record)
                            self._agent.current_request_tool_calls += 1  # Track per-request tool calls

                            # Add tool block to UI
                            block = live_ui.add_tool(tool_name, args)

                            # Emit tool call start event
                            self._agent._emit_event(
                                "tool.call_start",
                                {
                                    "tool_name": tool_name,
                                    "tool_id": tool_id,
                                    "arguments": args,
                                    "step": self._agent.step_count,
                                },
                            )

                            # Track execution time
                            tool_start_time = time.time()

                            # T1 boundary: preflight (permissions, hooks, argument
                            # preparation) has passed and execution is imminent.
                            # The intent is durable BEFORE the tool runs; a crash
                            # after this point leaves an open operation that
                            # recovery must treat as indeterminate.  A journal
                            # write failure blocks execution rather than run an
                            # unjournaled side effect.
                            journal_turn_id = str(self._agent.execution_context.get("turn_id", "direct"))
                            journal_args_hash = canonical_args_hash(tool_name, args)
                            self._agent._tool_journal.tool_intent(
                                journal_turn_id,
                                tool_id,
                                tool_name,
                                args,
                            )
                            recovery_mode = classify_recovery_mode(tool_name)
                            self._agent._emit_event(
                                "tool.intent",
                                {
                                    "operation_id": f"{journal_turn_id}:{tool_id}",
                                    "tool_name": tool_name,
                                    "tool_id": tool_id,
                                    "recovery_mode": recovery_mode,
                                },
                            )
                            set_attributes(
                                span,
                                {
                                    sc.ANKALOOP_TOOL_OPERATION_ID: f"{journal_turn_id}:{tool_id}",
                                    sc.ANKALOOP_TOOL_RECOVERY_MODE: recovery_mode,
                                },
                            )

                            # Execute tool
                            try:
                                tool_result = await executor.execute(tool_name, args)
                                self._activate_mcp_tools(
                                    tool_result,
                                    tools=tools,
                                    exposed_tools=exposed_tools,
                                    executor=executor,
                                    capability=capability,
                                )
                                tool_result_text = tool_result.model_text()
                                tool_result_images = list(getattr(tool_result, "images", None) or [])
                                if tool_result.success:
                                    tool_response_data = {
                                        "success": True,
                                        "content": tool_result_text,
                                    }
                                    live_ui.finish_tool(block, success=True, result=tool_result_text)
                                else:
                                    tool_response_data = {
                                        "success": False,
                                        "error": tool_result.error,
                                    }
                                    live_ui.finish_tool(block, success=False, result=tool_result_text)

                                # Run PostToolUse hooks
                                post_hook_output = await self._agent._run_post_tool_use_hooks(
                                    session_id=self._agent.session_id,
                                    tool_name=tool_name,
                                    tool_input=args,
                                    tool_response=tool_response_data,
                                    tool_use_id=tool_id,
                                    project_dir=workspace_root,
                                )

                                # Apply any response updates from hooks
                                if post_hook_output.updated_response:
                                    tool_result_text = json.dumps(post_hook_output.updated_response, ensure_ascii=False)

                                # Add hook feedback if any
                                if post_hook_output.feedback:
                                    tool_result_text += f"\n\n[Hook feedback: {post_hook_output.feedback}]"

                                # Calculate execution duration
                                tool_duration_ms = (time.time() - tool_start_time) * 1000

                                # Emit tool call complete event
                                tool_success = (
                                    tool_response_data.get("success", True)
                                    if isinstance(tool_response_data, dict)
                                    else True
                                )
                                self._agent._emit_event(
                                    "tool.call_complete",
                                    {
                                        "tool_name": tool_name,
                                        "tool_id": tool_id,
                                        "success": tool_success,
                                        "duration_ms": tool_duration_ms,
                                        "result_length": len(tool_result_text),
                                    },
                                )
                                record_tool_result(span, success=bool(tool_success), result=tool_result_text)

                                # Add tool result to messages (truncate large results)
                                MAX_TOOL_RESULT_LEN = 8000
                                truncated_result = tool_result_text
                                if len(tool_result_text) > MAX_TOOL_RESULT_LEN:
                                    truncated_result = tool_result_text[:MAX_TOOL_RESULT_LEN] + "\n... [truncated]"

                                tool_content: Any = truncated_result
                                if tool_result_images:
                                    tool_content = [
                                        {"type": "text", "text": truncated_result},
                                        *tool_result_images,
                                    ]
                                append_canonical(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tool_id,
                                        "name": tool_name,
                                        "content": tool_content,
                                    }
                                )
                                # T2 boundary: the result is now part of the
                                # conversation draft; journal the settlement.
                                self._agent._settle_tool_operation(
                                    journal_turn_id,
                                    tool_id,
                                    success=bool(tool_response_data.get("success", True)),
                                    duration_ms=tool_duration_ms,
                                    args_hash=journal_args_hash,
                                )

                            except asyncio.CancelledError:
                                tool_duration_ms = (time.time() - tool_start_time) * 1000
                                # No T2 is journaled here: execution was cut short
                                # mid-flight, so recovery keeps this intent open.
                                self._agent._emit_event(
                                    "tool.call_cancelled",
                                    {
                                        "tool_name": tool_name,
                                        "tool_id": tool_id,
                                        "success": False,
                                        "settled": False,
                                        "duration_ms": tool_duration_ms,
                                    },
                                )
                                raise
                            except Exception as e:
                                error_msg = f"Tool {tool_name} error: {type(e).__name__}: {e}"
                                live_ui.finish_tool(block, success=False, result=error_msg)

                                # Calculate execution duration
                                tool_duration_ms = (time.time() - tool_start_time) * 1000

                                # Emit tool call error event
                                self._agent._emit_event(
                                    "tool.call_error",
                                    {
                                        "tool_name": tool_name,
                                        "tool_id": tool_id,
                                        "success": False,
                                        "error": error_msg,
                                        "duration_ms": tool_duration_ms,
                                    },
                                )
                                record_error(span, e)

                                append_canonical(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tool_id,
                                        "name": tool_name,
                                        "content": error_msg,
                                    }
                                )
                                self._agent._settle_tool_operation(
                                    journal_turn_id,
                                    tool_id,
                                    success=False,
                                    duration_ms=tool_duration_ms,
                                    error=error_msg,
                                    args_hash=journal_args_hash,
                                )

                continue
            else:
                # No tool calls: the turn ends here unless the provider cut the
                # answer off (finish_reason="length"), in which case the model
                # is asked to continue and the chunks are concatenated.
                stop_reason = normalized_stop_reason(resp)
                if stop_reason in TRUNCATING_STOP_REASONS and answer_continuations < MAX_ANSWER_CONTINUATIONS:
                    answer_continuations += 1
                    chunk = resp.content or ""
                    partial_answer_parts.append(chunk)
                    logger.warning(
                        "Final answer stopped with finish_reason=%s; requesting continuation %d/%d",
                        stop_reason,
                        answer_continuations,
                        MAX_ANSWER_CONTINUATIONS,
                    )
                    status.update(f"[bold]Agent {self._agent.name}[/bold] - Continuing truncated answer...")
                    # The continuation exchange stays out of the committed
                    # delta: history keeps only the concatenated final message.
                    messages.append({"role": "assistant", "content": chunk})
                    messages.append({"role": "user", "content": ANSWER_CONTINUATION_PROMPT})
                    continue

                if partial_answer_parts:
                    resp = replace(resp, content="".join(partial_answer_parts) + (resp.content or ""))
                    partial_answer_parts.clear()

                final_text = apply_truncation_notice(resp.content or "", stop_reason)

                # Persist the final assistant message in the turn delta (with
                # its reasoning trace when the provider opted into
                # reasoning echo), so the next turn replays it from history.
                append_canonical(assistant_history_message(resp))

                status.update(f"[bold]Agent {self._agent.name}[/bold] - ✅ Complete")
                return completed(final_text)

        # Max steps reached
        status.update(f"[bold]Agent {self._agent.name}[/bold] - ⚠️ Max steps reached")
        raise self._agent._max_steps_reached(self._agent.max_steps)
