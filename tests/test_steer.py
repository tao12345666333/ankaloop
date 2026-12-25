"""Tests for injecting user instructions into an active turn."""

import asyncio
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

from ankaloop.agent import Agent, AgentExecutionError
from ankaloop.config import AnkaloopConfig, ChatConfig
from ankaloop.llm import ContextOverflowError, LLMResponse
from ankaloop.tools import create_default_tool_registry


def _config() -> AnkaloopConfig:
    return AnkaloopConfig(servers={}, chat=ChatConfig(model="test-model", api_key="test-key"))


@contextmanager
def _agent_env(tmp_path: Path):
    with (
        patch("ankaloop.agent.CONFIG_DIR", tmp_path / ".config" / "ankaloop"),
        patch("ankaloop.agent.load_config", return_value=_config()),
        patch("ankaloop.agent.get_memory_manager"),
        patch("ankaloop.agent.get_transcript_store"),
        patch("ankaloop.turn_service.TurnService._maybe_discover_gateway_metadata"),
    ):
        yield


async def _wait_for_idle(agent: Agent, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while agent.is_busy():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("agent did not become idle")
        await asyncio.sleep(0.01)


def _user_texts(agent: Agent) -> list[str]:
    return [str(m.get("content")) for m in agent.conversation_history if m.get("role") == "user"]


def _assistant_texts(agent: Agent) -> list[str]:
    return [str(m.get("content") or "") for m in agent.conversation_history if m.get("role") == "assistant"]


@pytest.mark.asyncio
async def test_steer_preserves_tool_results_and_persists_in_fifo_order(tmp_path: Path):
    with _agent_env(tmp_path):
        agent = Agent(session_id="steered-turn")
        agent.tool_registry.register(create_default_tool_registry(enable_task=False).get_tool("think"))
        responses = [
            LLMResponse(
                content="",
                tool_calls=[{"id": "call-1", "name": "think", "arguments": '{"thought":"one"}'}],
            ),
            LLMResponse(
                content="",
                tool_calls=[{"id": "call-2", "name": "think", "arguments": '{"thought":"two"}'}],
            ),
            LLMResponse(content="done"),
        ]
        requests: list[list[dict]] = []
        events: list[str] = []

        async def fake_llm(*args, **kwargs):
            requests.append(deepcopy(kwargs["messages"]))
            index = len(requests) - 1
            if index == 0:
                assert agent.steer("Use pytest instead")
            elif index == 1:
                assert agent.steer("Keep the existing changes")
                assert agent.steer("Then run the focused test")
            return responses[index]

        agent._call_llm = fake_llm
        agent.add_event_callback(lambda event_type, _data: events.append(event_type))
        agent._activate_steering("turn-1")
        assert agent.steer("Inspect the implementation first")
        result = await agent._process_message("Update the tests", tmp_path, stream=False, show_progress=False)
        agent._deactivate_steering("turn-1")

        assert result == "done"
        assert requests[0][-1] == {"role": "user", "content": "Inspect the implementation first"}
        assert requests[1][-2]["tool_call_id"] == "call-1"
        assert requests[1][-1] == {"role": "user", "content": "Use pytest instead"}
        assert requests[2][-3]["tool_call_id"] == "call-2"
        assert requests[2][-2:] == [
            {"role": "user", "content": "Keep the existing changes"},
            {"role": "user", "content": "Then run the focused test"},
        ]
        assert any(message.get("tool_call_id") == "call-1" for message in requests[2])
        assert events.count("message.steered") == 4
        reloaded = Agent(session_id="steered-turn")
        assert reloaded.conversation_history == agent.conversation_history
        assert _user_texts(reloaded) == [
            "Update the tests",
            "Inspect the implementation first",
            "Use pytest instead",
            "Keep the existing changes",
            "Then run the focused test",
        ]


@pytest.mark.asyncio
async def test_steer_is_thread_safe_and_starts_followup_turn(tmp_path: Path):
    with _agent_env(tmp_path):
        agent = Agent(session_id="steer-lifecycle", ephemeral=True)
        started = asyncio.Event()
        release = asyncio.Event()
        prompts: list[str] = []

        async def process(prompt, work_dir, stream, show_progress):
            prompts.append(prompt)
            if len(prompts) == 1:
                started.set()
                await release.wait()
            return "done"

        with patch.object(agent, "_process_message", side_effect=process):
            handle = await agent.submit("work", show_progress=False)
            await started.wait()
            assert await asyncio.to_thread(agent.steer, "change course")
            release.set()
            assert await handle.wait() == "done"
            await _wait_for_idle(agent)
        assert prompts == ["work", "change course"]
        assert agent.steer("too late") is False
        with pytest.raises(ValueError, match="must not be empty"):
            agent.steer("  ")


@pytest.mark.asyncio
async def test_steer_during_final_answer_runs_followup_turn(tmp_path: Path):
    with _agent_env(tmp_path):
        agent = Agent(session_id="steer-late", ephemeral=True)
        events: list[str] = []
        agent.add_event_callback(lambda event_type, _data: events.append(event_type))
        calls: list[list[dict]] = []
        steered: dict[str, bool] = {}

        async def fake_llm(llm_client, *, messages, tools=None, **kwargs):
            calls.append(deepcopy(messages))
            if len(calls) == 1:
                steered["accepted"] = agent.steer("Actually use pytest")
                return LLMResponse(content="answer one")
            return LLMResponse(content="answer two")

        agent._call_llm = fake_llm

        handle = await agent.submit("first prompt", work_dir=tmp_path, stream=False, show_progress=False)
        assert await handle.wait() == "answer one"
        await _wait_for_idle(agent)

        assert steered["accepted"] is True
        assert len(calls) == 2
        assert calls[1][-1] == {"role": "user", "content": "Actually use pytest"}
        assert any(m.get("role") == "assistant" and "answer one" in str(m.get("content")) for m in calls[1])
        assert _user_texts(agent) == ["first prompt", "Actually use pytest"]
        assert _assistant_texts(agent) == ["answer one", "answer two"]
        assert "message.steer_followup" in events


@pytest.mark.asyncio
async def test_step_zero_context_overflow_retry_redelivers_steered_messages(tmp_path: Path):
    with _agent_env(tmp_path):
        agent = Agent(session_id="steer-overflow", ephemeral=True)
        calls: list[list[dict]] = []

        async def fake_llm(llm_client, *, messages, tools=None, **kwargs):
            calls.append(deepcopy(messages))
            if len(calls) == 1:
                raise ContextOverflowError(
                    input_tokens=50_000,
                    context_window=10_000,
                    input_limit=10_000,
                )
            return LLMResponse(content="recovered")

        async def fake_compact(**kwargs):
            return bool(kwargs.get("force")), kwargs["system_prompt"], kwargs["history_to_add"]

        agent._call_llm = fake_llm
        agent.turn_service._maybe_compact_committed_turns = fake_compact

        agent._activate_steering("turn-1")
        assert agent.steer("stay on task")
        result = await agent._process_message("hi", tmp_path, stream=False, show_progress=False)
        agent._deactivate_steering("turn-1")

        assert result == "recovered"
        assert len(calls) == 2
        assert any("stay on task" in str(m.get("content")) for m in calls[0])
        assert any("stay on task" in str(m.get("content")) for m in calls[1])
        assert _user_texts(agent) == ["hi", "stay on task"]


@pytest.mark.asyncio
async def test_truncated_answer_continuation_keeps_steer_for_followup_turn(tmp_path: Path):
    with _agent_env(tmp_path):
        agent = Agent(session_id="steer-truncated", ephemeral=True)
        calls: list[list[dict]] = []
        steered: dict[str, bool] = {}

        async def fake_llm(llm_client, *, messages, tools=None, **kwargs):
            calls.append(deepcopy(messages))
            if len(calls) == 1:
                steered["accepted"] = agent.steer("STEER_TRUNCATED")
                return LLMResponse(content="part one ", stop_reason="length")
            if len(calls) == 2:
                return LLMResponse(content="part two")
            return LLMResponse(content="steered answer")

        agent._call_llm = fake_llm

        handle = await agent.submit("write", work_dir=tmp_path, stream=False, show_progress=False)
        assert await handle.wait() == "part one part two"
        await _wait_for_idle(agent)

        assert steered["accepted"] is True
        assert not any("STEER_TRUNCATED" in str(m.get("content")) for m in calls[1])
        assert calls[2][-1] == {"role": "user", "content": "STEER_TRUNCATED"}
        assert _user_texts(agent) == ["write", "STEER_TRUNCATED"]
        assert _assistant_texts(agent) == ["part one part two", "steered answer"]


@pytest.mark.asyncio
async def test_limited_tools_forced_final_carries_pending_steer(tmp_path: Path):
    with _agent_env(tmp_path):
        agent = Agent(session_id="steer-limited", ephemeral=True)
        agent.tool_registry.register(create_default_tool_registry(enable_task=False).get_tool("think"))
        calls: list[list[dict]] = []
        steered: dict[str, bool] = {}

        async def fake_llm(llm_client, *, messages, tools=None, **kwargs):
            calls.append(deepcopy(messages))
            if len(calls) == 1:
                steered["accepted"] = agent.steer("STEER_LIMITED")
                return LLMResponse(
                    content="",
                    tool_calls=[{"id": "call-1", "name": "think", "arguments": '{"thought":"x"}'}],
                )
            return LLMResponse(content="forced final answer")

        agent._call_llm = fake_llm

        with patch.object(agent, "_should_limit_tool_calls", return_value=True):
            handle = await agent.submit("go", work_dir=tmp_path, stream=False, show_progress=False)
            assert await handle.wait() == "forced final answer"
            await _wait_for_idle(agent)

        assert steered["accepted"] is True
        assert len(calls) == 2
        assert calls[1][-1] == {"role": "user", "content": "STEER_LIMITED"}
        assert _user_texts(agent) == ["go", "STEER_LIMITED"]
        assert [m.get("role") for m in agent.conversation_history] == [
            "user",
            "assistant",
            "tool",
            "user",
            "assistant",
        ]


@pytest.mark.asyncio
async def test_failed_turn_reports_undelivered_steer(tmp_path: Path):
    with _agent_env(tmp_path):
        agent = Agent(session_id="steer-failed", ephemeral=True)
        events: list[tuple[str, dict]] = []
        agent.add_event_callback(lambda event_type, data: events.append((event_type, data)))

        async def fake_llm(llm_client, *, messages, tools=None, **kwargs):
            agent.steer("lost instruction")
            raise RuntimeError("provider down")

        agent._call_llm = fake_llm

        handle = await agent.submit("go", work_dir=tmp_path, stream=False, show_progress=False)
        with pytest.raises(AgentExecutionError, match="provider down"):
            await handle.wait()
        await _wait_for_idle(agent)

        undelivered = [data for event_type, data in events if event_type == "message.steer_undelivered"]
        assert len(undelivered) == 1
        assert undelivered[0]["contents"] == ["lost instruction"]
        assert not any(event_type == "message.steer_followup" for event_type, _ in events)
