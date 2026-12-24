"""Tests for injecting user instructions into an active turn."""

import asyncio
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ankaloop.agent import Agent
from ankaloop.config import AnkaloopConfig, ChatConfig
from ankaloop.llm import LLMResponse
from ankaloop.tools import create_default_tool_registry


def _config() -> AnkaloopConfig:
    return AnkaloopConfig(servers={}, chat=ChatConfig(model="test-model", api_key="test-key"))


@pytest.mark.asyncio
async def test_steer_preserves_tool_results_and_persists_in_fifo_order(tmp_path: Path):
    with (
        patch("ankaloop.agent.CONFIG_DIR", tmp_path / ".config" / "ankaloop"),
        patch("ankaloop.agent.load_config", return_value=_config()),
        patch("ankaloop.agent.get_memory_manager"),
        patch("ankaloop.agent.get_transcript_store"),
        patch("ankaloop.turn_service.TurnService._maybe_discover_gateway_metadata"),
    ):
        agent = Agent(session_id="steered-turn")
        agent.tool_registry.register(create_default_tool_registry(enable_task=False).get_tool("think"))
        responses = [
            LLMResponse(content="", tool_calls=[{"id": "call-1", "name": "think", "arguments": '{"thought":"one"}'}]),
            LLMResponse(content="", tool_calls=[{"id": "call-2", "name": "think", "arguments": '{"thought":"two"}'}]),
            LLMResponse(content="done"),
        ]
        requests: list[list[dict]] = []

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
        reloaded = Agent(session_id="steered-turn")
        assert reloaded.conversation_history == agent.conversation_history
        assert [m["content"] for m in reloaded.conversation_history if m["role"] == "user"] == [
            "Update the tests",
            "Inspect the implementation first",
            "Use pytest instead",
            "Keep the existing changes",
            "Then run the focused test",
        ]


@pytest.mark.asyncio
async def test_steer_is_thread_safe_and_rejects_when_turn_is_inactive(tmp_path: Path):
    with (
        patch("ankaloop.agent.CONFIG_DIR", tmp_path / ".config" / "ankaloop"),
        patch("ankaloop.agent.load_config", return_value=_config()),
    ):
        agent = Agent(session_id="steer-lifecycle", ephemeral=True)
        release = asyncio.Event()
        started = asyncio.Event()

        async def process(*args):
            started.set()
            await release.wait()
            return "done"

        with patch.object(agent, "_process_message", side_effect=process):
            handle = await agent.submit("work", show_progress=False)
            await started.wait()
            assert await asyncio.to_thread(agent.steer, "change course")
            release.set()
            assert await handle.wait() == "done"
        assert agent.steer("too late") is False
        with pytest.raises(ValueError, match="must not be empty"):
            agent.steer("  ")
