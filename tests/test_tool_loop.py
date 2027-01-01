"""Tests for ToolLoop turn orchestration."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ankaloop.config import AnkaloopConfig, ChatConfig
from ankaloop.hooks import HookOutput
from ankaloop.llm import LLMResponse
from ankaloop.tool_loop import ANSWER_CONTINUATION_PROMPT, MAX_ANSWER_CONTINUATIONS, ToolLoop
from ankaloop.tools import create_default_tool_registry


def _run_turn(agent: MagicMock, client: MagicMock):
    with patch("ankaloop.llm.create_llm_client", return_value=client):
        loop = ToolLoop(agent)
        return asyncio.run(loop.run([], [], {}, False, MagicMock()))


class TestToolLoopClientCleanup:
    """ToolLoop owns the per-turn LLM client and must close it on the serving loop.

    The interactive CLI runs each prompt in its own ``asyncio.run`` loop. If the
    client is left for GC, the provider SDK's ``__del__`` schedules transport
    cleanup on a later loop and raises ``RuntimeError: Event loop is closed``.
    """

    def test_closes_llm_client_after_successful_turn(self):
        client = MagicMock()
        client.aclose = AsyncMock()
        agent = MagicMock()
        agent._enhanced_chat_with_tools = AsyncMock(return_value=("answer", []))

        result = _run_turn(agent, client)

        assert result == ("answer", [])
        client.aclose.assert_awaited_once()

    def test_closes_llm_client_after_failed_turn(self):
        client = MagicMock()
        client.aclose = AsyncMock()
        agent = MagicMock()
        agent._enhanced_chat_with_tools = AsyncMock(side_effect=RuntimeError("boom"))

        with pytest.raises(RuntimeError, match="boom"):
            _run_turn(agent, client)

        client.aclose.assert_awaited_once()


def _make_agent(responses: list[LLMResponse]) -> MagicMock:
    """Mock agent with just enough surface for the real loop to run."""
    agent = MagicMock()
    agent.max_steps = 10
    agent.name = "tester"
    agent.session_id = "s1"
    agent.execution_context = {}
    agent.tool_calls_history = []
    agent.current_conversation_tool_calls = []
    agent.agent_spec.tools = None
    agent.agent_spec.exclude_tools = None
    agent.agent_spec.can_delegate = False
    agent.services.tool_registry = {}
    agent._task_manager = None
    agent._resolve_model_name.return_value = "test-model"
    agent._fit_tool_context.side_effect = lambda messages, tools, budget: messages
    agent._call_llm = AsyncMock(side_effect=responses)
    agent._should_limit_tool_calls.return_value = False
    return agent


def _run_loop(agent: MagicMock):
    cfg = AnkaloopConfig(servers={}, chat=ChatConfig())
    with patch("ankaloop.tool_loop.get_model_context_window", return_value=200_000):
        loop = ToolLoop(agent)
        return asyncio.run(
            loop.enhanced_chat_with_tools(
                llm_client=MagicMock(model="test-model"),
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
                tool_registry={},
                stream=False,
                status=MagicMock(),
                return_message_delta=True,
                cfg=cfg,
            )
        )


class TestFinalAnswerCompletion:
    """The loop must not report truncated provider output as a clean success."""

    def test_plain_completion_returns_content(self):
        agent = _make_agent([LLMResponse(content="done", stop_reason="stop")])

        text, delta = _run_loop(agent)

        assert text == "done"
        assert delta[-1] == {"role": "assistant", "content": "done"}
        assert agent._call_llm.await_count == 1
        truncated = [c for c in agent._emit_event.call_args_list if c.args[0] == "message.truncated"]
        assert truncated == []

    def test_length_stop_continues_and_concatenates(self):
        agent = _make_agent(
            [
                LLMResponse(content="Hello wor", stop_reason="length"),
                LLMResponse(content="ld!", stop_reason="stop"),
            ]
        )

        text, delta = _run_loop(agent)

        assert text == "Hello world!"
        assert agent._call_llm.await_count == 2
        # The continuation round replays the partial answer plus the prompt
        # (positional: the mock holds the live list, which grows afterwards).
        second_call_messages = agent._call_llm.call_args.kwargs["messages"]
        assert second_call_messages[1] == {"role": "assistant", "content": "Hello wor"}
        assert second_call_messages[2] == {"role": "user", "content": ANSWER_CONTINUATION_PROMPT}
        # History commits only the concatenated message, without the exchange.
        assert delta[-1] == {"role": "assistant", "content": "Hello world!"}

    def test_truncation_marked_after_continuation_budget_exhausted(self):
        parts = [LLMResponse(content=chunk, stop_reason="length") for chunk in ("a", "b", "c", "d")]
        agent = _make_agent(parts)

        text, delta = _run_loop(agent)

        assert agent._call_llm.await_count == 1 + MAX_ANSWER_CONTINUATIONS
        assert text.startswith("abcd")
        assert "Response truncated" in text
        assert "finish_reason=length" in text
        # The committed history message stays clean; only the returned text is marked.
        assert delta[-1] == {"role": "assistant", "content": "abcd"}
        truncated = [c for c in agent._emit_event.call_args_list if c.args[0] == "message.truncated"]
        assert len(truncated) == 1
        assert truncated[0].args[1]["stop_reason"] == "length"
        assert truncated[0].args[1]["continuations"] == MAX_ANSWER_CONTINUATIONS

    def test_continued_answer_with_tool_calls_keeps_partial_text(self):
        """A continuation that produces tool calls must not lose earlier chunks."""
        agent = _make_agent(
            [
                LLMResponse(content="part1 ", stop_reason="length"),
                LLMResponse(
                    content="part2 ",
                    tool_calls=[{"id": "call_1", "name": "unknown-tool", "arguments": "{}"}],
                    stop_reason="stop",
                ),
                LLMResponse(content="done", stop_reason="stop"),
            ]
        )

        text, delta = _run_loop(agent)

        assert text == "done"
        tool_call_messages = [m for m in delta if m.get("tool_calls")]
        assert len(tool_call_messages) == 1
        assert tool_call_messages[0]["content"] == "part1 part2 "


class TestFailedToolResult:
    """A failing tool keeps its output: the model must not see only an exit code."""

    def test_failed_bash_call_reports_output_and_exit_code(self, tmp_path):
        agent = _make_agent(
            [
                LLMResponse(
                    content="run",
                    tool_calls=[
                        {
                            "id": "c1",
                            "name": "bash",
                            "arguments": json.dumps({"command": "echo boom; exit 3"}),
                        }
                    ],
                    stop_reason="tool_calls",
                ),
                LLMResponse(content="done", stop_reason="stop"),
            ]
        )
        agent.services.tool_registry = create_default_tool_registry(enable_task=False)
        agent._run_pre_tool_use_hooks = AsyncMock(return_value=HookOutput())
        agent._run_post_tool_use_hooks = AsyncMock(return_value=HookOutput())

        cfg = AnkaloopConfig(servers={}, chat=ChatConfig())
        with patch("ankaloop.tool_loop.get_model_context_window", return_value=200_000):
            loop = ToolLoop(agent)
            _text, delta = asyncio.run(
                loop.enhanced_chat_with_tools(
                    llm_client=MagicMock(model="test-model"),
                    messages=[{"role": "user", "content": "hi"}],
                    tools=[{"type": "function", "function": {"name": "bash"}}],
                    tool_registry={},
                    stream=False,
                    status=MagicMock(),
                    work_dir=tmp_path,
                    return_message_delta=True,
                    cfg=cfg,
                )
            )

        tool_messages = [m for m in delta if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        content = tool_messages[0]["content"]
        assert "boom" in content
        assert content.endswith("Error: Command exited with code 3")


class TestToolCallLimit:
    """Hitting a per-request tool limit ends the turn on a forced answer."""

    def test_forcing_the_final_answer_emits_an_event(self):
        agent = _make_agent(
            [
                LLMResponse(
                    content="",
                    tool_calls=[{"id": "c1", "name": "bash", "arguments": "{}"}],
                    stop_reason="tool_calls",
                ),
                LLMResponse(content="done", stop_reason="stop"),
            ]
        )
        agent._should_limit_tool_calls.return_value = True
        agent._drain_steers.return_value = []

        text, _delta = _run_loop(agent)

        assert text == "done"
        limited = [c for c in agent._emit_event.call_args_list if c.args[0] == "tool.call_limited"]
        assert len(limited) == 1
        assert limited[0].args[1]["tools"] == ["bash"]
        assert limited[0].args[1]["step"] == 1


class TestToolLoopCompactionAndOverflowRecovery:
    """Tests for append-only cache stability, mid-turn compaction, and overflow recovery."""

    def test_mid_turn_overflow_compacts_once_and_recovers(self):
        from ankaloop.compaction import CompactionConfig, SmartCompactor
        from ankaloop.llm import ContextOverflowError, TokenUsage

        call_count = 0
        observed_messages: list[list[dict]] = []

        async def fake_call_llm(llm_client, *, messages, **_kwargs):
            nonlocal call_count
            call_count += 1
            observed_messages.append([dict(m) for m in messages])
            if call_count == 1:
                return LLMResponse(
                    content="Checking file",
                    tool_calls=[{"id": "c1", "name": "unknown-tool", "arguments": "{}"}],
                    stop_reason="tool_calls",
                    usage=TokenUsage(input_tokens=500, output_tokens=50, total_tokens=550),
                )
            if call_count == 2:
                raise ContextOverflowError(
                    input_tokens=50_000,
                    context_window=32_768,
                    from_provider=True,
                    reported_context_window=32_768,
                )
            return LLMResponse(
                content="Recovered after mid-turn compaction",
                stop_reason="stop",
                usage=TokenUsage(input_tokens=300, output_tokens=20, total_tokens=320),
            )

        class FakeSummaryClient:
            model = "gw/small-model"

            def chat(self, **_kwargs):
                return LLMResponse(content="<active_task>Finish</active_task>", stop_reason="stop")

        agent = _make_agent([])
        agent._call_llm = AsyncMock(side_effect=fake_call_llm)
        agent._build_compaction_config = lambda _cfg: CompactionConfig(keep_recent_tokens=50)
        agent._smart_compactor = lambda *args, **kwargs: SmartCompactor(*args, **kwargs)

        cfg = AnkaloopConfig(servers={}, chat=ChatConfig(model="gw/small-model"))
        with patch("ankaloop.tool_loop.get_model_context_window", return_value=32_768):
            loop = ToolLoop(agent)
            text, _delta = asyncio.run(
                loop.enhanced_chat_with_tools(
                    llm_client=FakeSummaryClient(),
                    messages=[
                        {"role": "system", "content": "SYS"},
                        {"role": "user", "content": "Big history " * 600},
                    ],
                    tools=[],
                    tool_registry={},
                    stream=False,
                    status=MagicMock(),
                    return_message_delta=True,
                    cfg=cfg,
                )
            )

        assert text == "Recovered after mid-turn compaction"
        assert call_count == 3
        # Third call has compacted summary right after system prompt.
        assert observed_messages[2][0] == {"role": "system", "content": "SYS"}
        assert "Finish" in observed_messages[2][1]["content"]
        recovered_events = [c for c in agent._emit_event.call_args_list if c.args[0] == "context.overflow_recovered"]
        assert len(recovered_events) == 1

    def test_mid_turn_overflow_does_not_loop_more_than_once(self):
        from ankaloop.compaction import CompactionConfig, SmartCompactor
        from ankaloop.llm import ContextOverflowError

        call_count = 0

        async def always_overflow_step2(llm_client, *, messages, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return LLMResponse(
                    content="Step 1",
                    tool_calls=[{"id": "c1", "name": "unknown-tool", "arguments": "{}"}],
                    stop_reason="tool_calls",
                )
            raise ContextOverflowError(input_tokens=50_000, context_window=32_768, from_provider=True)

        class FakeSummaryClient:
            model = "gw/small-model"

            def chat(self, **_kwargs):
                return LLMResponse(content="<active_task>Compact</active_task>", stop_reason="stop")

        agent = _make_agent([])
        agent._call_llm = AsyncMock(side_effect=always_overflow_step2)
        agent._build_compaction_config = lambda _cfg: CompactionConfig(keep_recent_tokens=50)
        agent._smart_compactor = lambda *args, **kwargs: SmartCompactor(*args, **kwargs)

        cfg = AnkaloopConfig(servers={}, chat=ChatConfig(model="gw/small-model"))
        with (
            patch("ankaloop.tool_loop.get_model_context_window", return_value=32_768),
            pytest.raises(ContextOverflowError),
        ):
            loop = ToolLoop(agent)
            asyncio.run(
                loop.enhanced_chat_with_tools(
                    llm_client=FakeSummaryClient(),
                    messages=[
                        {"role": "system", "content": "SYS"},
                        {"role": "user", "content": "Huge prompt " * 600},
                    ],
                    tools=[],
                    tool_registry={},
                    stream=False,
                    status=MagicMock(),
                    return_message_delta=True,
                    cfg=cfg,
                )
            )
        # Call 1 (tool call) + Call 2 (overflow) + Call 3 (single retry after compact) = 3.
        assert call_count == 3

    def test_requires_reasoning_echo_backfills_compacted_assistant_messages(self):
        """Compacted summary checkpoints lack reasoning_content and must be backfilled for strict models."""
        seen_messages: list[list[dict]] = []

        async def capture_call(_client, *, messages, **_kwargs):
            seen_messages.append(messages)
            return LLMResponse(content="Decision A was MIG-4041.", stop_reason="stop")

        agent = _make_agent([])
        agent._call_llm = AsyncMock(side_effect=capture_call)

        compacted_input = [
            {"role": "system", "content": "SYS"},
            {"role": "assistant", "content": "[Previous conversation summary]\nDecision A: MIG-4041."},
            {"role": "user", "content": "What was Decision A?"},
        ]
        cfg = AnkaloopConfig(
            servers={},
            chat=ChatConfig(model="group/beam-all", requires_reasoning_echo=True),
        )
        loop = ToolLoop(agent)
        reply, _ = asyncio.run(
            loop.enhanced_chat_with_tools(
                llm_client=MagicMock(model="group/beam-all"),
                messages=compacted_input,
                tools=[],
                tool_registry={},
                stream=False,
                status=MagicMock(),
                return_message_delta=True,
                cfg=cfg,
            )
        )
        assert "MIG-4041" in reply
        assert len(seen_messages) == 1
        sent_summary = seen_messages[0][1]
        assert sent_summary["role"] == "assistant"
        assert sent_summary.get("reasoning_content")
        # Original persisted checkpoint dict is not mutated in place.
        assert "reasoning_content" not in compacted_input[1]
