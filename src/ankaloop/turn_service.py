"""Transactional conversation-turn orchestration."""

from __future__ import annotations

import asyncio
import logging
import uuid
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.text import Text

from .compaction import select_turns_to_compact
from .config import AnkaloopConfig, ChatConfig
from .content import build_user_content, prepend_text
from .llm import ContextOverflowError, ProviderError
from .session_state import CompactionCheckpoint, SessionState
from .tool_execution import ToolCallProtocolError
from .tracing import internal_span, set_attributes, tool_spec_names
from .tracing import semconv as sc

if TYPE_CHECKING:
    from .agent import Agent
logger = logging.getLogger(__name__)
MEMORY_REVIEW_TURN_INTERVAL = 10


class TurnDeadlineExceededError(RuntimeError):
    """A turn reached its cancellation deadline and was cancelled."""


class TurnService:
    """Own draft execution, commit/rollback, and best-effort projections."""

    def __init__(self, agent: Agent) -> None:
        self._agent = agent

    async def process_message(
        self,
        user_input: str,
        work_dir: Path | None,
        stream: bool,
        show_progress: bool,
        images: list[dict[str, Any]] | None = None,
    ) -> str:
        """Process a single message under a cancellation deadline.

        The deadline is a backstop for hangs that per-request LLM timeouts
        cannot reach (an agent stuck outside the guarded call path, e.g. on
        a silently-dead network connection). On expiry, cancellation starts;
        state rollback and other cancellation cleanup are awaited before
        ``TurnDeadlineExceededError`` is raised, so observed completion may
        extend beyond the configured deadline.
        """
        deadline = self._turn_deadline_seconds()
        if deadline and deadline > 0:
            timeout = asyncio.timeout(deadline)
            try:
                async with timeout:
                    return await self._process_message_inner(user_input, work_dir, stream, show_progress, images=images)
            except TimeoutError:
                if not timeout.expired():
                    raise
                self._agent._emit_event(
                    "turn.deadline_exceeded",
                    {"deadline_seconds": deadline, "user_input_preview": user_input[:120]},
                )
                raise TurnDeadlineExceededError(
                    f"Turn reached the {deadline:.0f}s cancellation deadline and was cancelled."
                ) from None
        return await self._process_message_inner(user_input, work_dir, stream, show_progress, images=images)

    def _turn_deadline_seconds(self) -> float:
        try:
            cfg = self._agent._resolve_turn_config()
        except Exception:
            cfg = None
        chat = cfg.chat if cfg is not None and cfg.chat is not None else ChatConfig()
        try:
            return max(0.0, float(chat.turn_deadline_seconds))
        except (TypeError, ValueError, AttributeError):
            return ChatConfig().turn_deadline_seconds

    async def _maybe_discover_gateway_metadata(self, turn_config: AnkaloopConfig) -> None:
        """Probe a custom gateway's ``/models`` endpoint once per base URL.

        Runs before context preparation and compaction so custom or prefixed
        gateway models (such as ``agn/agnes-3.0-flash``) resolve their true
        context window and output limit automatically when the gateway reports
        them.
        """
        from .compaction import resolve_model_context_window
        from .llm import BaseLLMClient, create_llm_client
        from .models_db import is_custom_gateway_base_url

        chat = turn_config.chat
        if not chat or not chat.model or not is_custom_gateway_base_url(chat.base_url):
            return
        resolution = resolve_model_context_window(
            chat.model,
            provider_id=chat.model_config.provider_id if chat.model_config else None,
            model_config=chat.model_config,
            base_url=chat.base_url,
        )
        if resolution.source in {"config", "calibrated", "gateway"}:
            return
        try:
            client = create_llm_client(chat)
        except Exception:
            return
        if not isinstance(client, BaseLLMClient):
            return
        try:
            await asyncio.to_thread(client.discover_gateway_metadata)
        except Exception as exc:
            logger.debug("Gateway metadata discovery failed: %s", exc)

    async def _process_message_inner(
        self,
        user_input: str,
        work_dir: Path | None,
        stream: bool,
        show_progress: bool,
        images: list[dict[str, Any]] | None = None,
    ) -> str:
        """
        Process a single message (internal implementation).

        This is the core message processing logic, extracted from run()
        to support queue-based processing.
        """
        # Adopt the persisted state first when this process was recreated
        # underneath the session, so the model sees the full store history
        # and the end-of-turn commit does not conflict on a stale revision.
        self._agent._sync_session_state_from_store()
        committed_state = self._agent._session_state
        draft = committed_state.clone()
        self._agent._apply_session_state(draft)
        self._agent._reset_current_conversation_tool_calls()

        # Run UserPromptSubmit hooks
        try:
            prompt_hook_output = await self._agent._run_user_prompt_hooks(
                session_id=self._agent.session_id,
                prompt=user_input,
                project_dir=work_dir,
            )
        except BaseException:
            self._agent._apply_session_state(committed_state)
            raise

        # Check if hook denied the prompt
        if not prompt_hook_output.continue_execution:
            if prompt_hook_output.stop_reason:
                self._agent.console.print(f"[yellow]Prompt blocked: {prompt_hook_output.stop_reason}[/yellow]")
            self._agent._apply_session_state(committed_state)
            return prompt_hook_output.stop_reason or "Prompt blocked by hook"

        # Show hook feedback if any
        if prompt_hook_output.feedback:
            self._agent.console.print(f"[dim]Hook: {prompt_hook_output.feedback}[/dim]")

        # Journal the durable start of this turn.  turn_id is assigned by the
        # runtime before the processor runs, so the journal and the eventual
        # commit share one identity.  Best-effort: a failure here must not
        # block the turn, but it is logged loudly because crash evidence for
        # the whole turn is then missing.
        turn_id = str(self._agent.execution_context.get("turn_id", uuid.uuid4()))
        try:
            self._agent._tool_journal.turn_started(turn_id)
        except Exception as exc:
            logger.warning("Tool journal turn_started write failed: %s", exc)

        user_content = build_user_content(user_input, images)
        turn_messages: list[dict[str, Any]] = [{"role": "user", "content": user_content}]

        try:
            with self._agent._create_progress_context(show_progress) as status:
                status.update(f"[bold]Agent {self._agent.name}[/bold] thinking...")

                # Prepare messages with conversation history
                # Freeze provider and related settings for this turn. A
                # `/model use` or config-file edit affects the next turn, but
                # cannot mix providers between chat, compaction, and memory.
                turn_config = self._agent._resolve_turn_config()
                await self._maybe_discover_gateway_metadata(turn_config)
                checkpoint_generation = draft.checkpoint.generation if draft.checkpoint is not None else 0
                dynamic_skill_context: str | None = None
                with internal_span(sc.SPAN_PREPARE_CONTEXT) as prepare_span:
                    history_to_add = draft.model_context(turn_messages)
                    conversation_tokens = self._agent._estimate_tokens(history_to_add)
                    system_prompt, dynamic_skill_context = self._agent.context_builder.get_turn_system_prompt(
                        work_dir,
                        user_input=user_input,
                        conversation_tokens=conversation_tokens,
                        checkpoint_generation=checkpoint_generation,
                        cfg=turn_config,
                    )
                    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

                    # Build tools before compaction so their schemas are included in
                    # the request-size decision.
                    tools, tool_registry = await self._agent._build_tools_and_registry(
                        user_input=user_input,
                        conversation_history=history_to_add,
                        cfg=turn_config,
                    )
                    set_attributes(
                        prepare_span,
                        {
                            sc.ANKALOOP_CONTEXT_TOKENS: conversation_tokens,
                            sc.ANKALOOP_TOOLS_EXPOSED: tool_spec_names(tools),
                        },
                    )

                # Apply proactive compaction if live context exceeds the threshold.
                compacted_now, system_prompt, history_to_add = await self._maybe_compact_committed_turns(
                    draft=draft,
                    turn_messages=turn_messages,
                    system_prompt=system_prompt,
                    history_to_add=history_to_add,
                    tools=tools,
                    work_dir=work_dir,
                    user_input=user_input,
                    status=status,
                    turn_config=turn_config,
                    force=False,
                )
                if compacted_now:
                    messages[0]["content"] = system_prompt

                def _assemble_request_messages(
                    sys_prompt: str,
                    hist: list[dict[str, Any]],
                    skill_addendum: str | None,
                ) -> list[dict[str, Any]]:
                    assembled: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}, *hist]
                    if skill_addendum and len(assembled) > 1 and assembled[-1].get("role") == "user":
                        last_user = dict(assembled[-1])
                        last_user["content"] = prepend_text(last_user.get("content") or "", skill_addendum)
                        assembled[-1] = last_user
                    return assembled

                messages = _assemble_request_messages(system_prompt, history_to_add, dynamic_skill_context)

                # Run chat with tools, with one reactive overflow recovery attempt
                # if the provider or preflight reports context overflow on entry.
                try:
                    result, tool_messages = await self._agent._run_with_tools(
                        messages=messages,
                        tools=tools,
                        tool_registry=tool_registry,
                        stream=stream,
                        status=status,
                        work_dir=work_dir,
                        cfg=turn_config,
                    )
                except ContextOverflowError as overflow_err:
                    if overflow_err.partial_output:
                        raise
                    logger.warning(
                        "Context overflow detected (%s); attempting single compact-and-retry recovery",
                        overflow_err,
                    )
                    recovered, system_prompt, history_to_add = await self._maybe_compact_committed_turns(
                        draft=draft,
                        turn_messages=turn_messages,
                        system_prompt=system_prompt,
                        history_to_add=history_to_add,
                        tools=tools,
                        work_dir=work_dir,
                        user_input=user_input,
                        status=status,
                        turn_config=turn_config,
                        force=True,
                    )
                    if not recovered:
                        logger.warning("Context overflow recovery could not compact any additional committed turns")
                        raise
                    self._agent._emit_event(
                        "context.overflow_recovered",
                        {
                            "scope": "turn",
                            "context_window": overflow_err.context_window,
                            "reported_context_window": overflow_err.reported_context_window,
                        },
                    )
                    messages = _assemble_request_messages(system_prompt, history_to_add, dynamic_skill_context)
                    try:
                        result, tool_messages = await self._agent._run_with_tools(
                            messages=messages,
                            tools=tools,
                            tool_registry=tool_registry,
                            stream=stream,
                            status=status,
                            work_dir=work_dir,
                            cfg=turn_config,
                        )
                    except ContextOverflowError:
                        logger.error("Context overflow recovery failed after one compact-and-retry attempt")
                        raise

                turn_messages.extend(tool_messages)
                # The tool loop commits the final assistant message (with its
                # reasoning_content) into the delta when it completes; only
                # add a bare one here when that didn't happen (e.g. a mocked
                # or legacy delta ending on tool results).
                if not (
                    turn_messages
                    and turn_messages[-1].get("role") == "assistant"
                    and not turn_messages[-1].get("tool_calls")
                ):
                    turn_messages.append({"role": "assistant", "content": result})
                self._agent._capture_session_state(draft)
                draft.commit_turn(
                    turn_id,
                    turn_messages,
                )
                turn_count = self._agent._conversation_turn_count(draft.messages)
                periodic_review_due = (
                    not self._agent.ephemeral
                    and turn_count - self._agent._last_memory_review_turn_count >= MEMORY_REVIEW_TURN_INTERVAL
                )
                if periodic_review_due:
                    draft.last_memory_review_turn_count = turn_count
                self._agent._commit_session_state(draft)
                try:
                    self._agent._tool_journal.turn_committed(turn_id, draft.revision)
                except Exception as exc:
                    logger.warning("Tool journal turn_committed write failed: %s", exc)
                if periodic_review_due:
                    self._agent._schedule_periodic_memory_review(
                        conversation_snapshot=draft.messages,
                        system_prompt=system_prompt,
                        work_dir=work_dir,
                        cfg=turn_config,
                    )

                if not self._agent.ephemeral:
                    # Best-effort projections for normal persistent conversations.
                    try:
                        memory_mgr = self._agent._memory_manager(self._agent._resolve_memory_project_root(work_dir))
                        history_user = user_input
                        image_count = len(images or [])
                        if image_count:
                            marker = f"[{image_count} image(s) attached]"
                            history_user = f"{user_input}\n{marker}" if user_input else marker
                        summary = self._agent._format_conversation_history_entry(history_user, result)
                        memory_mgr.append_history(
                            content=summary,
                            session_id=self._agent.session_id,
                            tags=["conversation"],
                            scope=self._agent._memory_history_scope(work_dir),
                        )
                    except Exception as e:
                        logger.debug(f"Memory history logging failed (non-critical): {e}")

                    try:
                        self._agent.services.transcript_store.append_turn(
                            session_id=self._agent.session_id,
                            user=history_user,
                            assistant=result,
                            source=str(self._agent.execution_context.get("source", "agent")),
                            chat_id=self._agent.execution_context.get("telegram_chat_id"),
                        )
                    except Exception as e:
                        logger.debug(f"Transcript indexing failed (non-critical): {e}")

                return result

        except asyncio.CancelledError:
            self._agent._apply_session_state(committed_state)
            self._journal_turn_terminal(turn_id, cancelled=True)
            raise
        except (ProviderError, ToolCallProtocolError) as e:
            self._agent._apply_session_state(committed_state)
            self._journal_turn_terminal(turn_id, error=f"{type(e).__name__}")
            raise
        except Exception as e:
            self._agent._apply_session_state(committed_state)
            self._journal_turn_terminal(turn_id, error=f"{type(e).__name__}: {e}")
            if isinstance(e, self._agent._execution_exception_types()):
                raise
            self._agent.console.print(Text.assemble(("Agent execution failed: ", "red"), str(e)))
            raise self._agent._agent_execution_error(f"Agent execution failed: {e}") from e

    async def _maybe_compact_committed_turns(
        self,
        *,
        draft: SessionState,
        turn_messages: list[dict[str, Any]],
        system_prompt: str,
        history_to_add: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        work_dir: Path | None,
        user_input: str,
        status: Any,
        turn_config: AnkaloopConfig,
        force: bool,
    ) -> tuple[bool, str, list[dict[str, Any]]]:
        """Compact a prefix of committed turns when live context exceeds threshold or on overflow."""
        from .llm import create_llm_client

        cfg = turn_config
        chat_cfg = cfg.chat
        model = self._agent._resolve_model_name(cfg)
        compaction_chat = replace(chat_cfg) if chat_cfg else ChatConfig()
        compaction_chat.model = model

        client = create_llm_client(compaction_chat)
        self._agent._attach_context_overflow_observer(client)
        try:
            compaction_cfg = self._agent._build_compaction_config(cfg)
            compactor = self._agent._smart_compactor(
                client,
                model,
                config=compaction_cfg,
                model_config=chat_cfg.model_config if chat_cfg else None,
                provider_id=chat_cfg.api_type if chat_cfg else None,
                base_url=chat_cfg.base_url if chat_cfg else None,
            )

            probe_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}, *history_to_add]
            request_tokens, has_api_usage = self._agent._estimate_live_context_tokens(probe_messages, tools)
            threshold_fn = getattr(compactor, "effective_threshold_tokens", None)
            threshold = (
                threshold_fn(has_api_usage=has_api_usage) if callable(threshold_fn) else compactor.threshold_tokens
            )

            should_compact = force or (
                request_tokens > threshold
                and self._agent._estimate_tokens(history_to_add) >= compactor.config.min_tokens_to_compact
            )
            if not should_compact or not draft.turns:
                return False, system_prompt, history_to_add

            previous_covered_turns = draft.checkpoint.covered_turn_count if draft.checkpoint is not None else 0
            keep_recent = getattr(compactor.config, "keep_recent_tokens", None)
            if isinstance(keep_recent, int):
                effective_keep = keep_recent // 2 if force else keep_recent
                covered_turn_count = select_turns_to_compact(
                    draft.turns,
                    draft.messages,
                    previous_covered_turns=previous_covered_turns,
                    keep_recent_tokens=effective_keep,
                    min_preserve_turns=1,
                )
                if force and covered_turn_count <= previous_covered_turns:
                    # On reactive overflow recovery, allow compacting all committed
                    # turns so the current user prompt can still run.
                    covered_turn_count = len(draft.turns)
            else:
                preserve_turns = 0 if force else max(compactor.config.preserve_last // 2, 1)
                covered_turn_count = max(len(draft.turns) - preserve_turns, 0)

            if covered_turn_count <= previous_covered_turns:
                return False, system_prompt, history_to_add

            if not self._agent.ephemeral and not force:
                status.update(f"[bold]Agent {self._agent.name}[/bold] saving memories before compaction...")
                await self._agent._run_memory_review(
                    conversation_snapshot=history_to_add,
                    system_prompt=system_prompt,
                    work_dir=work_dir,
                    status=status,
                    cfg=turn_config,
                )
                self._agent._last_memory_review_turn_count = len(draft.turns) + 1

            status.update(f"[bold]Agent {self._agent.name}[/bold] compacting context...")
            covered_message_count = draft.turns[covered_turn_count - 1].end_message
            previous_message_count = draft.checkpoint.covered_message_count if draft.checkpoint is not None else 0
            checkpoint_input = deepcopy(draft.checkpoint.context) if draft.checkpoint is not None else []
            checkpoint_input.extend(deepcopy(draft.messages[previous_message_count:covered_message_count]))

            with internal_span(sc.SPAN_COMPACT_CONTEXT) as compact_span:
                checkpoint_context, compaction_result = await asyncio.to_thread(
                    compactor.compact_checkpoint,
                    checkpoint_input,
                )
                draft.checkpoint = CompactionCheckpoint(
                    context=checkpoint_context,
                    covered_message_count=covered_message_count,
                    covered_turn_count=covered_turn_count,
                    generation=(draft.checkpoint.generation + 1 if draft.checkpoint is not None else 1),
                    strategy=compaction_result.strategy_used.value,
                    strategy_version=1,
                    original_tokens=compaction_result.original_tokens,
                    compacted_tokens=compaction_result.compacted_tokens,
                )
                set_attributes(
                    compact_span,
                    {
                        sc.ANKALOOP_COMPACTION_STRATEGY: draft.checkpoint.strategy,
                        sc.ANKALOOP_COMPACTION_INPUT_TOKENS: compaction_result.original_tokens,
                        sc.ANKALOOP_COMPACTION_OUTPUT_TOKENS: compaction_result.compacted_tokens,
                        sc.ANKALOOP_COMPACTION_GENERATION: draft.checkpoint.generation,
                    },
                )

            self._agent._emit_event(
                "context.compacted",
                {
                    "input_tokens": compaction_result.original_tokens,
                    "output_tokens": compaction_result.compacted_tokens,
                    "forced": force,
                },
            )
            self._agent.reset_prefix_snapshot()
            new_history = draft.model_context(turn_messages)
            new_conversation_tokens = self._agent._estimate_tokens(new_history)
            new_system_prompt, _ = self._agent.context_builder.get_turn_system_prompt(
                work_dir,
                user_input=user_input,
                conversation_tokens=new_conversation_tokens,
                checkpoint_generation=draft.checkpoint.generation,
                cfg=turn_config,
            )
            self._agent.console.print("[dim]Context compacted to reduce token usage[/dim]")
            return True, new_system_prompt, new_history
        finally:
            await client.aclose()

    def _journal_turn_terminal(self, turn_id: str, *, cancelled: bool = False, error: str | None = None) -> None:
        """Best-effort terminal journal event so open intents become
        ``aborted_unsettled`` instead of suspected crashes."""
        try:
            if cancelled:
                self._agent._tool_journal.turn_cancelled(turn_id)
            else:
                self._agent._tool_journal.turn_failed(turn_id, error)
        except Exception as exc:
            logger.warning("Tool journal terminal write failed for turn %s: %s", turn_id, exc)
