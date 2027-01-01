"""Tool management endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from ...mcp_naming import is_mcp_tool_name
from ..models import ToolInfo, ToolListResponse

router = APIRouter(prefix="/tools", tags=["tools"])


def _tool_info(tool_spec: dict[str, Any], tool_name: str) -> ToolInfo:
    """Build a public tool description from its registered model schema."""
    function = tool_spec.get("function", {})
    return ToolInfo(
        name=tool_name,
        description=str(function.get("description", "")),
        parameters=function.get("parameters", {}) or {},
        source="mcp" if is_mcp_tool_name(tool_name) else "builtin",
    )


@router.get("", response_model=ToolListResponse)
async def list_tools() -> ToolListResponse:
    """List all available tools.

    Returns both built-in tools and MCP tools.
    """
    from ...tools import get_tool_registry

    tool_registry = get_tool_registry()
    tool_infos = []
    for tool_name in tool_registry.list_tools():
        tool_spec = tool_registry.get_tool_spec(tool_name)
        if tool_spec is None:
            continue
        tool_infos.append(_tool_info(tool_spec, tool_name))

    return ToolListResponse(tools=tool_infos, total=len(tool_infos))


@router.get("/categories")
async def list_tool_categories() -> dict:
    """List tools grouped by category."""
    from ...tools import get_tool_registry

    tool_registry = get_tool_registry()
    tool_names = tool_registry.list_tools()

    categories: dict[str, list[str]] = {
        "file": [],
        "code": [],
        "shell": [],
        "web": [],
        "mcp": [],
        "other": [],
    }

    for tool_name in tool_names:
        name_lower = tool_name.lower()

        if is_mcp_tool_name(tool_name) or "mcp" in name_lower:
            categories["mcp"].append(tool_name)
        elif any(k in name_lower for k in ["file", "read", "write", "edit"]):
            categories["file"].append(tool_name)
        elif any(k in name_lower for k in ["code", "lint", "format", "grep"]):
            categories["code"].append(tool_name)
        elif any(k in name_lower for k in ["bash", "shell", "command", "exec"]):
            categories["shell"].append(tool_name)
        elif any(k in name_lower for k in ["web", "browse", "fetch", "http"]):
            categories["web"].append(tool_name)
        else:
            categories["other"].append(tool_name)

    return {
        "categories": categories,
        "total": len(tool_names),
    }


@router.get("/{tool_name}")
async def get_tool(tool_name: str) -> ToolInfo:
    """Get details for a specific tool."""
    from ...tools import get_tool_registry

    tool_registry = get_tool_registry()
    tool_spec = tool_registry.get_tool_spec(tool_name)

    if tool_spec is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Tool not found: {tool_name}", "code": "TOOL_NOT_FOUND"},
        )

    return _tool_info(tool_spec, tool_name)
