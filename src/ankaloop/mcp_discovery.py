"""Model-facing MCP server directory, tool catalog, and on-demand discovery."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from .config import AnkaloopConfig
from .mcp_naming import (
    MCP_TOOL_SEARCH_TOOL_NAME,
    mcp_tool_name,
    unique_function_name,
)

_ASCII_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_CJK_RUN_RE = re.compile(r"[一-鿿]+")
_MAX_SERVER_DESCRIPTION_CHARS = 200


@dataclass(frozen=True)
class MCPToolCandidate:
    """One MCP tool that can be exposed to the model."""

    alias: str
    server: str
    tool_name: str
    description: str
    parameters: dict[str, Any]

    @property
    def spec(self) -> dict[str, Any]:
        """Return the provider-facing function schema."""
        return {
            "type": "function",
            "function": {
                "name": self.alias,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def selected_mcp_servers(cfg: AnkaloopConfig) -> list[str]:
    """Return the enabled MCP server names for this configuration."""
    chat_cfg = cfg.chat
    if chat_cfg and chat_cfg.mcp_tools_enabled is False:
        return []
    if chat_cfg and chat_cfg.mcp_servers:
        return [name for name in chat_cfg.mcp_servers if name in cfg.servers]
    return list(cfg.servers.keys())


def mcp_server_directory(cfg: AnkaloopConfig) -> str:
    """Render the stable MCP server directory kept in the system prompt."""
    servers = selected_mcp_servers(cfg)
    if not servers:
        return ""

    lines = ["<mcp_servers>", "Configured MCP servers:"]
    for name in servers:
        description = " ".join(cfg.servers[name].description.split())
        if description:
            if len(description) > _MAX_SERVER_DESCRIPTION_CHARS:
                description = description[: _MAX_SERVER_DESCRIPTION_CHARS - 3].rstrip() + "..."
            lines.append(f"- {name}: {description}")
        else:
            lines.append(f"- {name}")
    example_server = servers[0]
    lines.extend(
        [
            "MCP tools are not listed in your tool definitions until they are discovered. "
            f"Use the {MCP_TOOL_SEARCH_TOOL_NAME} tool to find and activate tools from a server: "
            f'call it with server="{example_server}" to list that server\'s tools, or with '
            'query="..." to search by task. Activated tools become callable on your next step.',
            "</mcp_servers>",
        ]
    )
    return "\n".join(lines)


def build_mcp_tool_candidates(
    server_tools: dict[str, list[dict[str, Any]]],
    *,
    allows: Callable[[str], bool] | None = None,
    reserved_names: Iterable[str] = (),
) -> list[MCPToolCandidate]:
    """Build deterministic provider-safe tool candidates from listed MCP tools.

    Aliases are assigned in server and tool order with the same uniqueness rule
    used everywhere else, so discovery and per-turn tool construction agree.
    """
    taken = set(reserved_names)
    candidates: list[MCPToolCandidate] = []
    for server_name, tools in server_tools.items():
        for info in tools:
            tname = str(info.get("name") or "tool")
            alias = unique_function_name(mcp_tool_name(server_name, tname), taken)
            if allows is not None and not allows(alias):
                continue
            taken.add(alias)
            parameters = info.get("inputSchema")
            if not isinstance(parameters, dict) or not parameters:
                parameters = {"type": "object"}
            candidates.append(
                MCPToolCandidate(
                    alias=alias,
                    server=server_name,
                    tool_name=tname,
                    description=str(info.get("description", "") or ""),
                    parameters=parameters,
                )
            )
    return candidates


def rank_mcp_tools(
    candidates: list[MCPToolCandidate],
    *,
    query: str = "",
    server: str | None = None,
    limit: int = 8,
) -> tuple[list[MCPToolCandidate], int, bool]:
    """Rank candidates for a search request.

    Returns ``(selected, scoped_count, matched_query)``. When a query has no
    keyword match, the first tools in scope are returned as a fallback so the
    model can still choose by description instead of getting an empty result.
    """
    scoped = candidates
    if server:
        server_lower = server.strip().lower()
        scoped = [candidate for candidate in candidates if candidate.server.lower() == server_lower]

    query = query.strip()
    if not query:
        return scoped[:limit], len(scoped), False

    query_tokens = _tokenize(query)
    scored: list[tuple[float, int, MCPToolCandidate]] = []
    for index, candidate in enumerate(scoped):
        score = _score_candidate(candidate, query_tokens)
        scored.append((score, index, candidate))

    matched = [item for item in scored if item[0] > 0]
    if matched:
        matched.sort(key=lambda item: (-item[0], item[1]))
        return [candidate for _score, _index, candidate in matched[:limit]], len(matched), True
    return scoped[:limit], len(scoped), False


def get_search_mcp_tools_schema() -> dict[str, Any]:
    """Return the tool schema for MCP tool discovery."""
    return {
        "type": "function",
        "function": {
            "name": MCP_TOOL_SEARCH_TOOL_NAME,
            "description": (
                "Discover and activate tools from the configured MCP servers. "
                "MCP tools are not included in your tool list until you discover them, so call "
                "this tool when the task may need an MCP server. Pass query to search by intent, "
                "server to list every tool on one server, or both. The returned tools are "
                "activated immediately and become callable on your next step. Call it again to "
                "activate more tools."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords describing the task or capability you need.",
                    },
                    "server": {
                        "type": "string",
                        "description": "Optional configured MCP server name to list its tools.",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "Maximum number of tools to return (default: 8).",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    }


def _tokenize(text: str) -> set[str]:
    lower = text.lower()
    tokens = set(_ASCII_WORD_RE.findall(lower))
    for run in _CJK_RUN_RE.findall(lower):
        if len(run) == 1:
            tokens.add(run)
        else:
            tokens.update(run[index : index + 2] for index in range(len(run) - 1))
    return tokens


def _score_candidate(candidate: MCPToolCandidate, query_tokens: set[str]) -> float:
    name_text = f"{candidate.server} {candidate.tool_name} {candidate.alias.replace('_', ' ')}"
    name_tokens = _tokenize(name_text)
    description_tokens = _tokenize(candidate.description)
    name_overlap = len(query_tokens & name_tokens)
    description_overlap = len(query_tokens & description_tokens)
    return float(name_overlap * 2 + description_overlap)
