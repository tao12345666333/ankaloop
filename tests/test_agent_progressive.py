from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from ankaloop.agent import Agent
from ankaloop.config import AnkaloopConfig, ChatConfig, ContextConfig, Server
from ankaloop.mcp_naming import is_mcp_tool_name, is_valid_function_name


@pytest.mark.asyncio
async def test_build_tools_progressive_filters_non_relevant(monkeypatch):
    cfg = AnkaloopConfig(
        servers={},
        chat=ChatConfig(model="unknown-model", mcp_tools_enabled=False),
        context=ContextConfig(
            progressive_tools=True,
            tool_relevance_threshold=0.95,
            min_prompt_budget=1800,
        ),
    )
    monkeypatch.setattr("ankaloop.agent.load_config", lambda: cfg)

    agent = Agent()
    tools, registry = await agent._build_tools_and_registry(
        user_input="hello",
        conversation_history=[{"role": "user", "content": "hello"}],
    )

    names = {tool["function"]["name"] for tool in tools}
    assert {"read_file", "grep", "think"}.issubset(names)
    assert "task" not in names
    assert registry == {}


@pytest.mark.asyncio
async def test_mcp_tools_are_exposed_under_provider_safe_names(monkeypatch):
    """MCP aliases must satisfy the strictest provider naming rule and stay reversible."""
    cfg = AnkaloopConfig(
        servers={"tavily": Server(url="https://mcp.example.com/mcp")},
        chat=ChatConfig(model="unknown-model", mcp_tools_enabled=True),
        context=ContextConfig(progressive_tools=False),
    )
    monkeypatch.setattr("ankaloop.agent.load_config", lambda: cfg)
    monkeypatch.setattr(
        "ankaloop.agent.list_mcp_tools",
        AsyncMock(
            return_value=[
                {"name": "tavily_search", "description": "search", "inputSchema": {"type": "object"}},
                {"name": "tavily.extract", "description": "extract", "inputSchema": {"type": "object"}},
                {"name": "tavily extract", "description": "extract again", "inputSchema": {"type": "object"}},
            ]
        ),
    )

    agent = Agent()
    tools, registry = await agent._build_tools_and_registry(user_input="search the web")

    names = [tool["function"]["name"] for tool in tools]
    assert all(is_valid_function_name(name) for name in names)
    assert not any("." in name for name in names)

    mcp_names = [name for name in names if is_mcp_tool_name(name)]
    assert mcp_names == [
        "mcp__tavily__tavily_search",
        "mcp__tavily__tavily_extract",
        "mcp__tavily__tavily_extract_2",
    ]
    # Aliases stay reversible so dispatch can reach the original MCP tool.
    assert registry == {
        "mcp__tavily__tavily_search": ("tavily", "tavily_search"),
        "mcp__tavily__tavily_extract": ("tavily", "tavily.extract"),
        "mcp__tavily__tavily_extract_2": ("tavily", "tavily extract"),
    }


@pytest.mark.asyncio
async def test_frozen_tool_set_adds_mcp_tools_when_user_mentions_server(monkeypatch):
    cfg = AnkaloopConfig(
        servers={"context": Server(url="https://mcp.example.com/mcp")},
        chat=ChatConfig(model="unknown-model", mcp_tools_enabled=True),
        context=ContextConfig(progressive_tools=True, freeze_prompt_prefix=True),
    )
    monkeypatch.setattr("ankaloop.agent.load_config", lambda: cfg)
    monkeypatch.setattr(
        "ankaloop.agent.list_mcp_tools",
        AsyncMock(
            return_value=[
                {"name": "search", "description": "Search the web", "inputSchema": {"type": "object"}},
                {"name": "scrape", "description": "Fetch a web page", "inputSchema": {"type": "object"}},
            ]
        ),
    )

    agent = Agent(session_id="mcp-server-mention-freeze-test", ephemeral=True)

    # Turn 1 never mentions the server, so the frozen tool set starts with built-ins only.
    tools, registry = await agent._build_tools_and_registry(
        user_input="hello",
        conversation_history=[{"role": "user", "content": "hello"}],
        cfg=cfg,
    )
    names = {tool["function"]["name"] for tool in tools}
    assert not any(is_mcp_tool_name(name) for name in names)
    assert registry == {}

    # Turn 2 names the server naturally; its tools join the frozen set and stay dispatchable.
    tools, registry = await agent._build_tools_and_registry(
        user_input="用 context 搜索看看 grok5 的消息",
        conversation_history=[{"role": "user", "content": "用 context 搜索看看 grok5 的消息"}],
        cfg=cfg,
    )
    names = {tool["function"]["name"] for tool in tools}
    assert {"mcp__context__search", "mcp__context__scrape"}.issubset(names)
    assert registry == {
        "mcp__context__search": ("context", "search"),
        "mcp__context__scrape": ("context", "scrape"),
    }


@pytest.mark.asyncio
async def test_prefix_freeze_keeps_system_prompt_and_tool_order_stable_across_turns(monkeypatch, tmp_path):
    """System prompt stays byte-identical and tools stay monotonically pinned & sorted."""
    cfg = AnkaloopConfig(
        servers={},
        chat=ChatConfig(model="gpt-5.5", mcp_tools_enabled=False),
        context=ContextConfig(
            progressive_tools=True,
            progressive_skills=True,
            freeze_prompt_prefix=True,
        ),
    )
    monkeypatch.setattr("ankaloop.agent.CONFIG_DIR", tmp_path / ".config" / "ankaloop")
    monkeypatch.setattr("ankaloop.agent.load_config", lambda: cfg)

    agent = Agent(session_id="prefix-freeze-test", ephemeral=True)

    sys_turn1, _ = agent.context_builder.get_turn_system_prompt(
        tmp_path,
        user_input="inspect the login module",
        conversation_tokens=1_000,
        checkpoint_generation=0,
        cfg=cfg,
    )
    sys_turn2, _ = agent.context_builder.get_turn_system_prompt(
        tmp_path,
        user_input="now remember this preference and refactor auth",
        conversation_tokens=80_000,
        checkpoint_generation=0,
        cfg=cfg,
    )
    # Byte-for-byte identical system prompt despite different user_input & 80x larger conversation!
    assert sys_turn1 == sys_turn2

    tools_turn1, _ = await agent._build_tools_and_registry(
        user_input="remember this preference in memory",
        conversation_history=[{"role": "user", "content": "remember this preference in memory"}],
        cfg=cfg,
    )
    names_turn1 = [t["function"]["name"] for t in tools_turn1]
    assert names_turn1 == sorted(names_turn1)
    assert "memory" in names_turn1

    # Turn 2 has unrelated input, yet "memory" remains pinned (monotonic union) and sorted.
    tools_turn2, _ = await agent._build_tools_and_registry(
        user_input="hello",
        conversation_history=[{"role": "user", "content": "hello"}],
        cfg=cfg,
    )
    names_turn2 = [t["function"]["name"] for t in tools_turn2]
    assert names_turn2 == sorted(names_turn2)
    assert set(names_turn1).issubset(set(names_turn2))

    # After compaction resets the prefix snapshot, checkpoint generation 1 refreshes cleanly.
    agent.reset_prefix_snapshot()
    assert agent._pinned_tool_names == set()
    sys_post_compact, _ = agent.context_builder.get_turn_system_prompt(
        tmp_path,
        user_input="after compaction",
        conversation_tokens=2_000,
        checkpoint_generation=1,
        cfg=cfg,
    )
    assert isinstance(sys_post_compact, str) and len(sys_post_compact) > 0


@pytest.mark.asyncio
async def test_turn_level_overflow_recovery_calibrates_window_and_retries_once(monkeypatch, tmp_path):
    """An unknown gateway model overflowing on turn entry calibrates, compacts, and recovers."""
    from unittest.mock import patch

    from ankaloop.compaction import clear_calibrated_context_windows, get_calibrated_context_window
    from ankaloop.llm import LLMResponse, TokenUsage

    clear_calibrated_context_windows()
    try:
        cfg = AnkaloopConfig(
            servers={},
            chat=ChatConfig(
                base_url="https://gw.example/v1",
                model="gw/unknown-tiny-model",
                api_type="openai",
                mcp_tools_enabled=False,
            ),
            context=ContextConfig(freeze_prompt_prefix=True, compact_keep_recent_tokens=100),
        )
        monkeypatch.setattr("ankaloop.agent.CONFIG_DIR", tmp_path / ".config" / "ankaloop")
        monkeypatch.setattr("ankaloop.agent.load_config", lambda: cfg)

        class GatewayOverflowError(Exception):
            status_code = 400

        call_log: list[str] = []

        class FakeGatewayClient:
            model = "gw/unknown-tiny-model"
            provider = "openai"
            _base_url = "https://gw.example/v1"

            def set_context_overflow_callback(self, _cb):
                pass

            def invalidate_request_limit_cache(self):
                pass

            def chat(self, *, messages, **_kwargs):
                # Compaction summary call uses cache_retention="none".
                call_log.append("summary")
                return LLMResponse(
                    content="<active_task>Continue</active_task><goal>Ship fix</goal>",
                    stop_reason="stop",
                )

            async def achat(self, *, messages, **_kwargs):
                call_log.append("chat")
                if call_log.count("chat") == 1:
                    raise GatewayOverflowError(
                        "This model's maximum context length is 32768 tokens. However, your messages resulted in 40000 tokens."
                    )
                return LLMResponse(
                    content="Recovered cleanly!",
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=1_000,
                        cached_input_tokens=400,
                        output_tokens=20,
                        total_tokens=1_420,
                    ),
                )

            async def aclose(self):
                pass

        with (
            patch("ankaloop.models_db.load_models_cache", return_value=None),
            patch("ankaloop.llm.create_llm_client", return_value=FakeGatewayClient()),
        ):
            agent = Agent(session_id="overflow-e2e-test")
            for idx in range(3):
                agent._session_state.commit_turn(
                    f"turn-{idx}",
                    [
                        {"role": "user", "content": f"old user {idx} " * 80},
                        {"role": "assistant", "content": f"old assistant {idx} " * 80},
                    ],
                )
            agent._apply_session_state(agent._session_state)
            agent._save_conversation_history()

            reply = await agent._process_message("latest question", tmp_path, stream=False, show_progress=False)

        assert reply == "Recovered cleanly!"
        assert call_log == ["chat", "summary", "chat"]
        # Window was runtime-calibrated from the provider error.
        assert get_calibrated_context_window("gw/unknown-tiny-model", base_url="https://gw.example/v1") == 32_768
        assert agent._session_state.checkpoint is not None
        assert agent._session_state.checkpoint.generation == 1
    finally:
        clear_calibrated_context_windows()


def test_cache_telemetry_tracks_missed_tokens_and_resets_on_compaction(monkeypatch, tmp_path):
    """Missed tokens track unexpected drops >1024 below prior prompt baseline."""
    from ankaloop.llm import LLMResponse, TokenUsage

    cfg = AnkaloopConfig(servers={}, chat=ChatConfig(model="claude-sonnet-5-5"))
    monkeypatch.setattr("ankaloop.agent.CONFIG_DIR", tmp_path / ".config" / "ankaloop")
    monkeypatch.setattr("ankaloop.agent.load_config", lambda: cfg)

    agent = Agent(session_id="cache-telemetry-test", ephemeral=True)

    # Call 1: cold write of 10,000 tokens.
    agent._record_llm_usage(
        LLMResponse(
            content="a",
            usage=TokenUsage(input_tokens=2_000, cache_write_input_tokens=8_000, output_tokens=50),
        ),
        estimated_input_tokens=9_500,
        context_window=200_000,
        model="claude-sonnet-5-5",
    )
    assert agent.total_cache_missed_tokens == 0

    # Call 2: clean cache hit (9,500 cached vs 10,000 baseline -> 500 <= 1024 noise ignored).
    agent._record_llm_usage(
        LLMResponse(
            content="b",
            usage=TokenUsage(input_tokens=1_500, cached_input_tokens=9_500, output_tokens=50),
        ),
        estimated_input_tokens=10_500,
        context_window=200_000,
        model="claude-sonnet-5-5",
    )
    assert agent.total_cache_missed_tokens == 0

    # Call 3: cache unexpectedly dropped (only 2,000 cached vs 11,000 baseline -> 9,000 missed).
    agent._record_llm_usage(
        LLMResponse(
            content="c",
            usage=TokenUsage(input_tokens=10_000, cached_input_tokens=2_000, output_tokens=50),
        ),
        estimated_input_tokens=11_500,
        context_window=200_000,
        model="claude-sonnet-5-5",
    )
    assert agent.total_cache_missed_tokens == 9_000

    # Compaction resets baseline so the planned post-compaction cold call is NOT counted as missed.
    agent.reset_cache_baseline()
    agent._record_llm_usage(
        LLMResponse(
            content="d",
            usage=TokenUsage(input_tokens=3_000, cache_write_input_tokens=2_000, output_tokens=50),
        ),
        estimated_input_tokens=5_000,
        context_window=200_000,
        model="claude-sonnet-5-5",
    )
    assert agent.total_cache_missed_tokens == 9_000

    summary = agent.get_token_usage_summary()
    assert summary["total_cache_missed_tokens"] == 9_000
    assert summary["cache_hit_rate"] > 0.0
