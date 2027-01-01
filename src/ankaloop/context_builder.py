"""Context and tool-schema construction for agents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .compaction import estimate_request_tokens, estimate_tokens
from .config import AnkaloopConfig, ContextConfig
from .mcp_discovery import (
    MCP_TOOL_SEARCH_TOOL_NAME,
    build_mcp_tool_candidates,
    mcp_server_directory,
    selected_mcp_servers,
)
from .mcp_naming import tier_override_for
from .memory_review import MEMORY_GUIDANCE
from .progressive.context_budget import estimate_text_tokens
from .progressive.usage_tracker import ToolUsageTracker
from .tool_execution import ToolCapability

if TYPE_CHECKING:
    from .agent import Agent


def _repair_tool_call_pairing(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure assistant tool_calls and tool results stay strictly paired.

    Gemini-family backends reject requests where a function-call turn is not
    followed by exactly one function-response part per call. History that
    passes through trimming or compaction can lose responses, so missing ones
    are synthesized and orphaned tool results are dropped.
    """
    repaired: list[dict[str, Any]] = []
    pending_ids: list[str] = []
    pending_names: dict[str, str] = {}

    def flush_pending() -> None:
        for call_id in pending_ids:
            tool_result: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": call_id,
                "content": "[Tool result unavailable: synthesized to keep tool-call history paired]",
            }
            # Strict providers reject an empty function name, so only carry the
            # name when the paired call actually reported one. Provider
            # extra_content (e.g. Gemini thought signatures) stays on the call.
            paired_name = pending_names.get(call_id)
            if paired_name:
                tool_result["name"] = paired_name
            repaired.append(tool_result)
        pending_ids.clear()
        pending_names.clear()

    for message in messages:
        role = message.get("role")
        if role == "assistant" and message.get("tool_calls"):
            flush_pending()
            repaired.append(message)
            for call in message["tool_calls"]:
                if not isinstance(call, dict):
                    continue
                call_id = call.get("id")
                if isinstance(call_id, str) and call_id:
                    pending_ids.append(call_id)
                    function = call.get("function")
                    if isinstance(function, dict) and isinstance(function.get("name"), str):
                        pending_names[call_id] = function["name"]
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if call_id in pending_ids:
                pending_ids.remove(call_id)
                repaired.append(message)
            # Orphaned tool results are dropped.
        else:
            flush_pending()
            repaired.append(message)
    flush_pending()
    return repaired


class ContextBuilder:
    """Own context-building operations while retaining Agent patch seams."""

    def __init__(self, agent: Agent) -> None:
        self._agent = agent

    def get_system_prompt(
        self,
        work_dir: Path | None = None,
        user_input: str = "",
        *,
        conversation_tokens: int,
        cfg: AnkaloopConfig | None = None,
    ) -> str:
        """Get the system prompt budgeted against the actual model conversation."""
        resolved_work_dir = work_dir.resolve() if work_dir else Path.cwd()
        work_dir_str = str(resolved_work_dir)
        cfg = cfg or self._agent._resolve_turn_config()
        context_cfg = cfg.context or ContextConfig()
        model_name = self._agent._resolve_model_name(cfg)

        budget = self._agent._calculate_context_budget(
            conversation_tokens,
            model_name=model_name,
            model_config=cfg.chat.model_config if cfg.chat else None,
            context_config=context_cfg,
            base_url=cfg.chat.base_url if cfg.chat else None,
        )

        # Note: MCP tools info will be loaded asynchronously during execution
        mcp_tools_info: list[dict[str, Any]] = []

        prompt_vars = {
            "work_dir": work_dir_str,
            "agent_name": self._agent.agent_spec.name,
            "mcp_tools": json.dumps(mcp_tools_info, indent=2),
        }

        # Build base system prompt
        try:
            base_prompt = self._agent.agent_spec.system_prompt.format(**prompt_vars)
        except KeyError as e:
            self._agent.console.print(f"[yellow]Warning: Missing template variable {e}[/yellow]")
            base_prompt = self._agent.agent_spec.system_prompt

        # Load project rules from AGENTS.md files
        project_rules = self._agent._load_project_rules(resolved_work_dir)

        # Get skills information
        skill_manager = self._agent._skill_manager()

        # Ensure skills are discovered (includes built-in skills)
        if not skill_manager.get_all_skills():
            skill_manager.discover_skills(resolved_work_dir)

        # Build skills context
        skills_summary = ""
        skills_content = ""
        if context_cfg.progressive_skills:
            skill_result = self._agent._progressive_skill_view.build_prompt(
                skills=skill_manager.get_skills(),
                user_input=user_input,
                active_skills={s.name for s in skill_manager.get_active_skills()},
                budget_tokens=budget.skills,
                relevance_threshold=context_cfg.skill_relevance_threshold,
            )
            skills_summary = skill_result.prompt
        else:
            combined_skills = "\n\n".join(
                part
                for part in (
                    skill_manager.build_skills_summary(),
                    skill_manager.get_active_skills_content(),
                )
                if part
            )
            skills_summary = self._agent._trim_to_token_budget(combined_skills, budget.skills)

        # Get session-frozen persona and memory context. Freezing keeps the
        # prompt prefix stable across a long Telegram session.
        persona_context, memory_context = self._agent._get_memory_prompt_context(work_dir)

        capability = ToolCapability.from_spec(
            self._agent.agent_spec.tools,
            self._agent.agent_spec.exclude_tools,
            self._agent.agent_spec.can_delegate,
        )
        search_tool_visible = (
            capability.allows(MCP_TOOL_SEARCH_TOOL_NAME)
            and tier_override_for(MCP_TOOL_SEARCH_TOOL_NAME, context_cfg.tool_tiers) != "hidden"
        )
        mcp_directory = mcp_server_directory(cfg) if search_tool_visible else ""

        # Respect per-component budgets for every system-prompt section.
        base_with_guidance = base_prompt + "\n\n" + MEMORY_GUIDANCE
        if mcp_directory:
            base_with_guidance += "\n\n" + mcp_directory
        base_prompt = self._agent._trim_to_token_budget(
            base_with_guidance,
            budget.base_prompt,
        )
        if project_rules:
            project_rules = self._agent._trim_to_token_budget(project_rules, budget.rules)
        if persona_context:
            persona_context = self._agent._trim_to_token_budget(persona_context, budget.memory)
        remaining_memory_budget = max(budget.memory - estimate_text_tokens(persona_context), 0)
        if memory_context:
            memory_context = self._agent._trim_to_token_budget(memory_context, remaining_memory_budget)
        if skills_content:
            skills_content = self._agent._trim_to_token_budget(skills_content, budget.skills)

        # Combine all parts
        combined_prompt = base_prompt
        if persona_context:
            combined_prompt = persona_context + "\n\n" + combined_prompt
        if project_rules:
            combined_prompt += "\n\n" + project_rules
        if skills_summary:
            combined_prompt += "\n\n" + skills_summary
        if memory_context:
            combined_prompt += "\n\n" + memory_context
        if skills_content:
            combined_prompt += "\n\n" + skills_content

        self._agent._emit_event(
            "context.budget_allocated",
            {
                "model": model_name,
                "conversation_tokens": conversation_tokens,
                "prompt_budget": budget.prompt_budget,
                "tools_budget": budget.tools,
                "skills_budget": budget.skills,
                "memory_budget": budget.memory,
                "rules_budget": budget.rules,
            },
        )

        return combined_prompt

    def get_turn_system_prompt(
        self,
        work_dir: Path | None = None,
        user_input: str = "",
        *,
        conversation_tokens: int,
        checkpoint_generation: int = 0,
        cfg: AnkaloopConfig | None = None,
    ) -> tuple[str, str | None]:
        """Return ``(system_prompt, dynamic_skill_context)`` for a live turn.

        When ``context.freeze_prompt_prefix`` is enabled (the default), the
        system prompt is rendered once per ``(checkpoint_generation, work_dir,
        model)`` using a fixed budget so the prompt prefix stays byte-identical
        across turns and preserves provider prompt caches. Newly relevant or
        activated skills are returned as ``dynamic_skill_context`` to append
        at the tail of the turn instead of mutating ``messages[0]``.
        """
        cfg = cfg or self._agent._resolve_turn_config()
        context_cfg = cfg.context or ContextConfig()
        if not context_cfg.freeze_prompt_prefix:
            return (
                self._agent._get_system_prompt(
                    work_dir,
                    user_input=user_input,
                    conversation_tokens=conversation_tokens,
                    cfg=cfg,
                ),
                None,
            )

        resolved_work_dir = work_dir.resolve() if work_dir else Path.cwd()
        model_name = self._agent._resolve_model_name(cfg)
        freeze_key = (checkpoint_generation, str(resolved_work_dir), model_name)

        if self._agent._frozen_prefix_key != freeze_key or not self._agent._frozen_system_prompt:
            # Render once at conversation_tokens=0 and empty user_input so the
            # static system prompt prefix (base + persona + rules + skills
            # catalog + frozen memory) never shifts as conversation grows.
            frozen = self._agent._get_system_prompt(
                work_dir,
                user_input="",
                conversation_tokens=0,
                cfg=cfg,
            )
            self._agent._frozen_prefix_key = freeze_key
            self._agent._frozen_system_prompt = frozen
            self._agent._injected_skill_names = set()

        dynamic_skill_context = self._collect_dynamic_skill_addendum(
            resolved_work_dir=resolved_work_dir,
            user_input=user_input,
            context_cfg=context_cfg,
            model_name=model_name,
            cfg=cfg,
        )
        return self._agent._frozen_system_prompt, dynamic_skill_context

    def _collect_dynamic_skill_addendum(
        self,
        *,
        resolved_work_dir: Path,
        user_input: str,
        context_cfg: ContextConfig,
        model_name: str,
        cfg: AnkaloopConfig,
    ) -> str | None:
        """Build an append-only addendum for skills newly matched/activated this turn."""
        if not context_cfg.progressive_skills or not user_input.strip():
            return None
        skill_manager = self._agent._skill_manager()
        if not skill_manager.get_all_skills():
            skill_manager.discover_skills(resolved_work_dir)
        skills = skill_manager.get_skills()
        if not skills:
            return None

        active_names = {s.name for s in skill_manager.get_active_skills()}
        already_injected = self._agent._injected_skill_names
        skill_by_name = {s.name: s for s in skills}
        addendum_parts: list[str] = []

        budget = self._agent._calculate_context_budget(
            0,
            model_name=model_name,
            model_config=cfg.chat.model_config if cfg.chat else None,
            context_config=context_cfg,
            base_url=cfg.chat.base_url if cfg.chat else None,
        )
        remaining = budget.skills

        for name in sorted(active_names):
            if name in already_injected:
                continue
            skill = skill_by_name.get(name)
            if not skill:
                continue
            rendered = self._agent._progressive_skill_view._render_full(skill)
            cost = estimate_text_tokens(rendered)
            if cost <= remaining:
                addendum_parts.append(rendered)
                remaining -= cost
                already_injected.add(name)

        scored: list[tuple[Any, float]] = []
        for skill in skills:
            if skill.name in active_names or skill.name in already_injected or not skill.auto_trigger:
                continue
            score = self._agent._relevance_scorer.score_skill(
                skill_name=skill.name,
                skill_description=skill.description,
                user_input=user_input,
                active_skills=active_names,
            )
            if score >= context_cfg.skill_relevance_threshold:
                scored.append((skill, score))

        scored.sort(key=lambda item: (-item[1], item[0].name))
        for skill, _score in scored:
            rendered = self._agent._progressive_skill_view._render_overview(skill)
            cost = estimate_text_tokens(rendered)
            if cost <= remaining:
                addendum_parts.append(rendered)
                remaining -= cost
                already_injected.add(skill.name)

        if not addendum_parts:
            return None
        return "<relevant_skills>\n" + "\n\n".join(addendum_parts) + "\n</relevant_skills>"

    async def build_tools_and_registry(
        self,
        user_input: str = "",
        conversation_history: list[dict[str, Any]] | None = None,
        *,
        cfg: AnkaloopConfig | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, tuple[str, str]]]:
        """Build list of available tools and registry for MCP tool dispatch.

        Combined method to avoid duplicate MCP server calls.

        Returns:
            Tuple of (tools list, registry dict)
        """
        tools: list[dict[str, Any]] = []
        registry: dict[str, tuple[str, str]] = {}
        conversation = conversation_history or self._agent.conversation_history

        capability = ToolCapability.from_spec(
            self._agent.agent_spec.tools,
            self._agent.agent_spec.exclude_tools,
            self._agent.agent_spec.can_delegate,
        )

        cfg = cfg or self._agent._resolve_turn_config()
        selected = selected_mcp_servers(cfg)

        tool_registry = self._agent.services.tool_registry
        for tool_name in tool_registry.list_tools():
            if tool_name == MCP_TOOL_SEARCH_TOOL_NAME and not selected:
                continue
            if not capability.allows(tool_name):
                continue
            tool_spec = tool_registry.get_tool_spec(tool_name)
            if tool_spec:
                tools.append(tool_spec)

        # Load MCP tools asynchronously (single call per server). Server and
        # tool names are untrusted, and providers disagree on legal function
        # names (Kimi rejects the dots Gemini accepts), so every MCP tool is
        # exposed under a sanitized alias that the registry maps back to its
        # (server, tool) pair.
        exposed_names = {tool_name for tool in tools if (tool_name := tool.get("function", {}).get("name"))}
        server_tools: dict[str, list[dict[str, Any]]] = {}
        for name in selected:
            try:
                server = cfg.servers[name]
                server_tools[name] = await self._agent._list_mcp_tools(server)
            except (OSError, ValueError, KeyError) as e:
                self._agent.console.print(f"[yellow]MCP tool discovery failed for server {name}:[/yellow] {e}")

        for candidate in build_mcp_tool_candidates(
            server_tools,
            allows=capability.allows,
            reserved_names=exposed_names,
        ):
            tools.append(candidate.spec)
            registry[candidate.alias] = (candidate.server, candidate.tool_name)

        context_cfg = cfg.context or ContextConfig()
        if not context_cfg.progressive_tools:
            return tools, registry

        conversation_tokens = 0 if context_cfg.freeze_prompt_prefix else estimate_tokens(conversation)
        budget = self._agent._calculate_context_budget(
            conversation_tokens,
            model_name=self._agent._resolve_model_name(cfg),
            model_config=cfg.chat.model_config if cfg.chat else None,
            context_config=context_cfg,
            base_url=cfg.chat.base_url if cfg.chat else None,
        )
        usage_snapshot = ToolUsageTracker.from_history(self._agent.tool_calls_history)
        pinned_tools = self._agent._pinned_tool_names or None

        selection = self._agent._progressive_tool_view.select_tools(
            tools=tools,
            user_input=user_input,
            conversation=conversation,
            usage=usage_snapshot,
            budget_tokens=budget.tools,
            relevance_threshold=context_cfg.tool_relevance_threshold,
            tier_overrides=context_cfg.tool_tiers,
            pinned_tools=pinned_tools,
            freeze_existing=context_cfg.freeze_prompt_prefix,
        )

        selected_tools = selection.selected_tools
        selected_names = {
            tool.get("function", {}).get("name", "") for tool in selected_tools if tool.get("function", {}).get("name")
        }
        if context_cfg.freeze_prompt_prefix:
            self._agent._pinned_tool_names.update(selected_names)
        filtered_registry = {name: ref for name, ref in registry.items() if name in selected_names}

        self._agent._emit_event(
            "context.tools_filtered",
            {
                "selected_count": len(selected_tools),
                "total_count": len(tools),
                "hidden_count": selection.hidden_count,
                "excluded_tools": selection.excluded_tools,
            },
        )

        return selected_tools, filtered_registry

    @staticmethod
    def fit_tool_context(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        token_budget: int,
    ) -> list[dict[str, Any]]:
        """Fit request-local tool exchanges into the model input budget."""
        fitted = [dict(message) for message in messages]
        if estimate_request_tokens(fitted, tools) <= token_budget:
            return _repair_tool_call_pairing(fitted)

        tool_indexes = [i for i, message in enumerate(fitted) if message.get("role") == "tool"]

        # Retain useful head/tail excerpts, shrinking oldest results first.
        for index in tool_indexes:
            content = fitted[index].get("content")
            if not isinstance(content, str) or len(content) <= 1200:
                continue
            fitted[index]["content"] = (
                content[:600] + "\n... [tool result trimmed for context budget] ...\n" + content[-600:]
            )
            if estimate_request_tokens(fitted, tools) <= token_budget:
                return fitted

        # Remove oldest complete tool-call batches, preferring the latest batch.
        batch_ranges: list[tuple[int, int]] = []
        index = 0
        while index < len(fitted):
            message = fitted[index]
            if message.get("role") != "assistant" or not message.get("tool_calls"):
                index += 1
                continue
            call_ids = {call.get("id") for call in message["tool_calls"]}
            end = index + 1
            seen_ids: set[str | None] = set()
            while end < len(fitted) and fitted[end].get("role") == "tool":
                seen_ids.add(fitted[end].get("tool_call_id"))
                end += 1
            if call_ids and call_ids <= seen_ids:
                batch_ranges.append((index, end))
            index = end

        for start, end in reversed(batch_ranges[:-1]):
            del fitted[start:end]
            if estimate_request_tokens(fitted, tools) <= token_budget:
                return fitted

        # If the newest result alone is too large, reduce all remaining results
        # to explicit placeholders rather than sending a known-oversized request.
        for message in fitted:
            if message.get("role") == "tool" and message.get("content"):
                message["content"] = "[Tool result omitted: context budget exceeded]"
        return _repair_tool_call_pairing(fitted)
