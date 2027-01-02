from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ..mcp_naming import (
    MCP_NAME_SEPARATOR,
    MCP_TOOL_PREFIX,
    MCP_TOOL_SEARCH_TOOL_NAME,
    is_mcp_tool_name,
    tier_override_for,
)
from .context_budget import estimate_text_tokens
from .relevance import RelevanceScorer, ToolTier
from .usage_tracker import ToolUsageSnapshot


@dataclass
class ToolSelectionResult:
    """Selected tools and metadata."""

    selected_tools: list[dict[str, Any]]
    hidden_count: int
    excluded_tools: list[str]


DEFAULT_TOOL_TIERS: dict[str, ToolTier] = {
    "read_file": ToolTier.ALWAYS,
    "grep": ToolTier.ALWAYS,
    "think": ToolTier.ALWAYS,
    "web_search": ToolTier.ALWAYS,
    "web_fetch": ToolTier.ALWAYS,
    "write_file": ToolTier.ALWAYS,
    "apply_patch": ToolTier.FREQUENT,
    "bash": ToolTier.ALWAYS,
    "todo": ToolTier.FREQUENT,
    "memory": ToolTier.ON_DEMAND,
    "task": ToolTier.ON_DEMAND,
    MCP_TOOL_SEARCH_TOOL_NAME: ToolTier.ALWAYS,
}


class ProgressiveToolView:
    """Select tool specs dynamically by relevance and budget."""

    def __init__(self, scorer: RelevanceScorer):
        self.scorer = scorer

    def select_tools(
        self,
        *,
        tools: list[dict[str, Any]],
        user_input: str,
        conversation: list[dict[str, Any]],
        usage: ToolUsageSnapshot,
        budget_tokens: int,
        relevance_threshold: float,
        tier_overrides: dict[str, str] | None = None,
        pinned_tools: set[str] | None = None,
        freeze_existing: bool = False,
    ) -> ToolSelectionResult:
        tier_overrides = tier_overrides or {}
        pinned = pinned_tools or set()
        # Once a checkpoint generation has established its frozen tool set,
        # avoid speculative relevance additions that mutate the tool prefix
        # and invalidate the entire conversation KV cache on later turns;
        # only explicit user tool mentions expand the frozen set.
        strict_frozen = bool(freeze_existing and pinned)
        from ..content import content_has_images, content_text

        conversation_text = "\n".join(
            content_text(m.get("content", "")) + (" [image attached]" if content_has_images(m.get("content")) else "")
            for m in conversation
        )

        tool_map = {self._tool_name(spec): spec for spec in tools if self._tool_name(spec)}
        relevant_tools = self._find_explicit_tool_mentions(user_input, set(tool_map.keys()))

        always: list[dict[str, Any]] = []
        candidates: list[tuple[dict[str, Any], float]] = []
        excluded: list[str] = []

        for spec in tools:
            name = self._tool_name(spec)
            if not name:
                continue

            tier = self._resolve_tier(name, tier_overrides)
            if tier == ToolTier.HIDDEN:
                excluded.append(name)
                continue

            if tier == ToolTier.ALWAYS or name in pinned:
                always.append(spec)
                continue

            if strict_frozen and name not in relevant_tools:
                excluded.append(name)
                continue

            score = self.scorer.score_tool(
                tool_name=name,
                tool_description=self._tool_description(spec),
                user_input=user_input,
                conversation_text=conversation_text,
                usage=usage,
                relevant_tools=relevant_tools,
            )

            if name in relevant_tools:
                score = 1.0
            elif tier == ToolTier.FREQUENT:
                score = min(score + 0.10, 1.0)

            candidates.append((spec, score))

        selected = list(always)
        remaining_budget = max(budget_tokens - self._estimate_specs_tokens(always), 0)

        candidates.sort(key=lambda item: (-item[1], self._tool_name(item[0])))
        for spec, score in candidates:
            if score < relevance_threshold:
                excluded.append(self._tool_name(spec))
                continue

            tool_tokens = self._estimate_spec_tokens(spec)
            if tool_tokens <= remaining_budget:
                selected.append(spec)
                remaining_budget -= tool_tokens
            else:
                excluded.append(self._tool_name(spec))

        # Keep deterministic alphabetical ordering so prompt cache prefixes
        # never break just because relevance scores shifted between turns.
        selected.sort(key=self._tool_name)

        hidden_count = max(len(tools) - len(selected), 0)
        return ToolSelectionResult(
            selected_tools=selected,
            hidden_count=hidden_count,
            excluded_tools=sorted({name for name in excluded if name}),
        )

    def _resolve_tier(self, tool_name: str, overrides: dict[str, str]) -> ToolTier:
        raw_override = tier_override_for(tool_name, overrides)
        if raw_override:
            try:
                return ToolTier(raw_override)
            except ValueError:
                pass

        if is_mcp_tool_name(tool_name):
            return ToolTier.ON_DEMAND

        return DEFAULT_TOOL_TIERS.get(tool_name, ToolTier.ON_DEMAND)

    @staticmethod
    def _find_explicit_tool_mentions(user_input: str, tool_names: set[str]) -> set[str]:
        lower = user_input.lower()
        mentioned = {name for name in tool_names if name.lower() in lower}
        # Mentioning an MCP server by name ("use context search", "用 context 搜索")
        # asks for that server's tools. Only the exact mcp__<server>__<tool> alias
        # used to count, so natural requests never exposed the tools and could not
        # expand a frozen tool set. Match the server segment as a distinct word so
        # server "context" is not selected by "contextual".
        server_matches: dict[str, bool] = {}
        for name in tool_names:
            if name in mentioned:
                continue
            server = ProgressiveToolView._mcp_server_name(name)
            if not server:
                continue
            if server not in server_matches:
                # Do not let the server segment inside a full alias expand to every
                # tool of that server; the alias itself already matched above.
                pattern = rf"(?<!mcp__)(?<![a-z0-9]){re.escape(server)}(?![a-z0-9])"
                server_matches[server] = re.search(pattern, lower) is not None
            if server_matches[server]:
                mentioned.add(name)
        return mentioned

    @staticmethod
    def _mcp_server_name(tool_name: str) -> str:
        if not is_mcp_tool_name(tool_name):
            return ""
        remainder = tool_name[len(MCP_TOOL_PREFIX) :]
        server, separator, _ = remainder.partition(MCP_NAME_SEPARATOR)
        return server.lower() if server and separator else ""

    @staticmethod
    def _tool_name(spec: dict[str, Any]) -> str:
        return str(spec.get("function", {}).get("name", ""))

    @staticmethod
    def _tool_description(spec: dict[str, Any]) -> str:
        return str(spec.get("function", {}).get("description", ""))

    @staticmethod
    def _estimate_spec_tokens(spec: dict[str, Any]) -> int:
        payload = json.dumps(spec, ensure_ascii=False, separators=(",", ":"))
        return estimate_text_tokens(payload)

    def _estimate_specs_tokens(self, specs: list[dict[str, Any]]) -> int:
        return sum(self._estimate_spec_tokens(spec) for spec in specs)
