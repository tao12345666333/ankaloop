import asyncio
import json
import re
import threading
import time
from unittest.mock import patch

import pytest

from ankaloop import tools as tools_module
from ankaloop.config import AnkaloopConfig, ChatConfig
from ankaloop.tools import (
    ApplyPatchTool,
    BashTool,
    GrepTool,
    ReadFileTool,
    ThinkTool,
    TodoTool,
    ToolResult,
    WebFetchTool,
    WebSearchTool,
    collapse_carriage_returns,
    get_tool_registry,
    truncate_middle,
)


def test_read_file_tool(tmp_path):
    test_file = tmp_path / "test.txt"
    test_file.write_text("hello world")

    tool = ReadFileTool()
    result = tool.execute(path=str(test_file))
    assert result.success
    assert "hello world" in result.content


def test_tool_result_model_text_keeps_output_of_a_failed_call():
    result = ToolResult(success=False, content="3 failed\nAssertionError", error="Command exited with code 1")

    text = result.model_text()

    assert text.startswith("3 failed\nAssertionError")
    assert text.endswith("Error: Command exited with code 1")


def test_tool_result_model_text_does_not_repeat_the_error_as_content():
    result = ToolResult(success=False, content="same message", error="same message")

    assert result.model_text() == "Error: same message"


def test_tool_result_model_text_falls_back_when_error_is_missing():
    assert ToolResult(success=False, content="").model_text() == "Error: tool call failed"
    assert ToolResult(success=False, content="partial output").model_text() == (
        "partial output\n\nError: tool call failed"
    )


def test_bash_tool_simple():
    tool = BashTool()
    result = tool.execute(command="echo test")
    assert result.success
    assert "test" in result.content


def test_bash_tool_uses_cwd(tmp_path):
    tool = BashTool()
    result = tool.execute(command="pwd", cwd=str(tmp_path))

    assert result.success
    assert str(tmp_path) in result.content
    assert result.metadata["cwd"] == str(tmp_path)


def test_bash_tool_truncates_large_output():
    tool = BashTool()
    result = tool.execute(command="printf '%*s' 7000 '' | tr ' ' x")

    assert result.success
    assert "chars omitted" in result.content
    assert result.metadata["truncated"] is True
    assert result.metadata["original_output_length"] > tool.MAX_OUTPUT_CHARS


def test_truncate_middle_keeps_the_head_and_a_larger_tail():
    lines = [f"line {index:04d} xxxxxx" for index in range(1000)]
    text = "\n".join(lines) + "\nlast error here\n"

    truncated, was_truncated = truncate_middle(text, 600)

    assert was_truncated
    assert truncated.startswith("line 0000")
    assert truncated.endswith("last error here\n")
    head, _, rest = truncated.partition("\n[... ")
    tail = rest.partition(" ...]\n")[2]
    assert len(tail) > len(head)
    match = re.search(r"lines (\d+)-(\d+) of 1001", rest)
    assert match is not None
    first_omitted, last_omitted = map(int, match.groups())
    assert first_omitted == len(head.splitlines()) + 1
    assert last_omitted == 1001 - tail.count("\n")
    assert "full.log" not in rest


def test_truncate_middle_points_at_the_saved_output():
    text = "\n".join(f"row {index}" for index in range(500))

    truncated, _ = truncate_middle(text, 400, full_path="/tmp/full.log")

    assert "/tmp/full.log" in truncated
    assert "grep -n PATTERN /tmp/full.log" in truncated
    assert "sed -n 'START,ENDp' /tmp/full.log" in truncated


def test_truncate_middle_leaves_short_output_alone():
    assert truncate_middle("hello", 100) == ("hello", False)


def test_collapse_carriage_returns_keeps_the_last_frame():
    assert collapse_carriage_returns("10%\r50%\r100%\ndone\r\nnext") == "100%\ndone\nnext"


def test_think_tool():
    tool = ThinkTool()
    result = tool.execute(thought="test reasoning")
    assert result.success
    assert "test reasoning" in result.content


def test_grep_repairs_singular_path_without_changing_its_public_api():
    tool = GrepTool()

    assert tool.prepare_model_arguments({"pattern": "x", "path": "src"}) == {
        "pattern": "x",
        "paths": ["src"],
    }
    assert tool.prepare_model_arguments({"pattern": "x", "path": "alias", "paths": ["canonical"]}) == {
        "pattern": "x",
        "paths": ["canonical"],
    }
    assert tool.prepare_model_arguments({"pattern": "x", "path": None}) == {
        "pattern": "x",
        "path": None,
    }


def test_registry_reports_unbindable_arguments_without_raw_typeerror():
    result = get_tool_registry().execute_tool("grep", pattern="x", path="src")

    assert not result.success
    assert result.error is not None
    assert result.error.startswith("Invalid arguments:")
    assert "Did you mean 'paths'?" in result.error
    assert "TypeError" not in result.error


def test_apply_patch_tool_reports_the_changed_lines(tmp_path):
    (tmp_path / "m.py").write_text("value = 1\n")
    patch = "*** Begin Patch\n*** Update File: m.py\n@@\n-value = 1\n+value = 2\n*** End Patch"

    result = ApplyPatchTool().execute(patch, _workspace_root=tmp_path)

    assert result.success
    assert "-value = 1" in result.content
    assert "+value = 2" in result.content


def test_edit_tool_enabled_controls_apply_patch_registry():
    cfg = AnkaloopConfig(
        servers={},
        chat=ChatConfig(write_tool_enabled=True, edit_tool_enabled=False),
    )
    with (
        patch.object(tools_module, "_default_registry", None),
        patch("ankaloop.config.load_config", return_value=cfg),
    ):
        registry = get_tool_registry()

    assert "write_file" in registry.list_tools()
    assert "apply_patch" not in registry.list_tools()


def test_web_search_tool_firecrawl_backend():
    tool = WebSearchTool()
    response = {
        "data": {
            "web": [
                {
                    "title": "Firecrawl Docs",
                    "url": "https://docs.firecrawl.dev",
                    "description": "Developer documentation",
                    "markdown": "Firecrawl can search and scrape the web.",
                }
            ]
        }
    }

    with patch("ankaloop.tools._firecrawl_search", return_value=response):
        result = tool.execute(query="firecrawl docs", backend="firecrawl", fetch_content=True)

    assert result.success
    assert "Firecrawl Docs" in result.content
    assert "https://docs.firecrawl.dev" in result.content


def test_web_tool_specs_hide_provider_details():
    specs = [WebSearchTool().get_spec(), WebFetchTool().get_spec()]

    for spec in specs:
        visible = json.dumps(spec).lower()
        assert "backend" not in visible
        assert "firecrawl" not in visible
        assert "preferred backend" not in visible
        assert re.search(r"\bexa\b", visible) is None


def test_internal_web_provider_defaults_do_not_require_config(monkeypatch):
    from ankaloop import config as config_module
    from ankaloop import tools

    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("ANKA_FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda: config_module.AnkaloopConfig(servers={}, chat=None),
    )

    assert tools._get_exa_server_config().url == "https://mcp.exa.ai/mcp"
    assert tools._get_firecrawl_server_config().url == "https://mcp.firecrawl.dev/v2/mcp"


def test_firecrawl_search_uses_mcp_when_no_api_key(monkeypatch):
    """Without an API key, the keyless MCP free tier is used (no REST call)."""
    from ankaloop import tools
    from ankaloop.config import Server

    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("ANKA_FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr(tools, "_get_firecrawl_server_config", lambda: Server(url="https://mcp.firecrawl.dev/v2/mcp"))

    mcp_response = {
        "data": {"web": [{"title": "Rust Async", "url": "https://rust-lang.org/async", "description": "async await"}]}
    }
    with (
        patch("ankaloop.tools._call_firecrawl_mcp", return_value=mcp_response) as mcp_call,
        patch("ankaloop.tools._call_firecrawl") as rest_call,
    ):
        result = tools._firecrawl_search({"query": "rust async", "limit": 3})

    assert result == mcp_response
    mcp_call.assert_called_once()
    rest_call.assert_not_called()
    # Confirm the keyless tool name and passthrough args.
    assert mcp_call.call_args.args[0] == "firecrawl_search"
    assert mcp_call.call_args.args[1]["query"] == "rust async"


def test_firecrawl_search_uses_rest_when_api_key_set(monkeypatch):
    """With an API key set, the REST API is used (higher rate limits, full tools)."""
    from ankaloop import tools
    from ankaloop.config import Server

    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-key")
    monkeypatch.setattr(tools, "_get_firecrawl_server_config", lambda: Server(url="https://mcp.firecrawl.dev/v2/mcp"))

    rest_response = {"data": {"web": []}}
    with (
        patch("ankaloop.tools._call_firecrawl", return_value=rest_response) as rest_call,
        patch("ankaloop.tools._call_firecrawl_mcp") as mcp_call,
    ):
        result = tools._firecrawl_search({"query": "rust async", "limit": 3})

    assert result == rest_response
    rest_call.assert_called_once()
    mcp_call.assert_not_called()


def test_web_search_tool_firecrawl_mcp_keyless(monkeypatch):
    """End-to-end: firecrawl backend routes through MCP when no API key is set."""
    from ankaloop import tools
    from ankaloop.config import Server

    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("ANKA_FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr(tools, "_get_firecrawl_server_config", lambda: Server(url="https://mcp.firecrawl.dev/v2/mcp"))

    mcp_response = {
        "data": {"web": [{"title": "Python Docs", "url": "https://docs.python.org", "description": "Python"}]}
    }
    tool = WebSearchTool()
    with (
        patch("ankaloop.tools._call_exa_tool", side_effect=Exception("exa unavailable")),
        patch("ankaloop.tools._call_firecrawl_mcp", return_value=mcp_response) as mcp_call,
        patch("ankaloop.tools._call_firecrawl") as rest_call,
    ):
        result = tool.execute(query="python docs", backend="auto")

    assert result.success
    assert "Python Docs" in result.content
    mcp_call.assert_called_once()
    rest_call.assert_not_called()


def test_web_fetch_tool_firecrawl_mcp_keyless(monkeypatch):
    """web_fetch firecrawl fallback uses MCP keyless tier without an API key."""
    from ankaloop import tools
    from ankaloop.config import Server

    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("ANKA_FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr(tools, "_get_firecrawl_server_config", lambda: Server(url="https://mcp.firecrawl.dev/v2/mcp"))

    mcp_response = {
        "data": {
            "markdown": "# Example\n\nThis is the fetched page content.",
            "metadata": {"title": "Example Page"},
        }
    }
    tool = WebFetchTool()
    with (
        patch("ankaloop.tools._call_exa_tool", side_effect=Exception("exa unavailable")),
        patch("ankaloop.tools._call_firecrawl_mcp", return_value=mcp_response) as mcp_call,
        patch("ankaloop.tools._call_firecrawl") as rest_call,
    ):
        result = tool.execute(url="https://example.com", backend="auto")

    assert result.success
    assert "Example Page" in result.content
    assert "fetched page content" in result.content
    mcp_call.assert_called_once()
    rest_call.assert_not_called()


def test_web_fetch_tool_auto_prefers_exa():
    tool = WebFetchTool()
    exa_response = {
        "content": [
            {
                "type": "text",
                "text": "Example Domain\nhttps://example.com\nThis domain is for use in examples.",
            }
        ]
    }

    with (
        patch("ankaloop.tools._call_exa_tool", return_value=exa_response),
        patch("ankaloop.tools._call_firecrawl") as firecrawl_call,
    ):
        result = tool.execute(url="https://example.com", backend="auto")

    assert result.success
    assert "Example Domain" in result.content
    firecrawl_call.assert_not_called()


class _FakeContextDevResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        if isinstance(self._body, str):
            raise ValueError("not json")
        return self._body


def _context_dev_env(monkeypatch, key=None):
    from ankaloop import tools

    monkeypatch.setattr(tools, "_context_dev_api_base", lambda: "https://api.context.dev/v1")
    if key is None:
        monkeypatch.delenv("ANKA_CONTEXT_DEV_API_KEY", raising=False)
        monkeypatch.delenv("CONTEXT_DEV_API_KEY", raising=False)
    else:
        monkeypatch.setenv("CONTEXT_DEV_API_KEY", key)


def test_context_dev_search_maps_results_and_skips_keyless_markdown(monkeypatch):
    from ankaloop import tools

    _context_dev_env(monkeypatch)
    body = {
        "results": [
            {
                "url": "https://docs.python.org/3/library/asyncio.html",
                "title": "asyncio",
                "description": "Asynchronous I/O",
                "markdown": {"markdown": None, "code": "NOT_REQUESTED"},
            }
        ],
        "request_id": "req-1",
    }
    with patch("ankaloop.tools.httpx.post", return_value=_FakeContextDevResponse(200, body)) as post:
        response = tools._context_dev_search({"query": "asyncio", "limit": 3})

    sent = post.call_args.kwargs["json"]
    assert sent == {"query": "asyncio", "numResults": 3}
    assert "markdownOptions" not in sent
    assert post.call_args.kwargs["headers"] == {"Content-Type": "application/json"}
    assert response["data"]["web"] == [
        {
            "title": "asyncio",
            "url": "https://docs.python.org/3/library/asyncio.html",
            "description": "Asynchronous I/O",
        }
    ]


def test_context_dev_search_requests_markdown_when_api_key_is_set(monkeypatch):
    from ankaloop import tools

    _context_dev_env(monkeypatch, key="ctx-test-key")
    body = {
        "results": [
            {
                "url": "https://example.com",
                "title": "Example",
                "description": "Example page",
                "markdown": {"markdown": "# Example", "code": "SUCCESS"},
            }
        ]
    }
    with patch("ankaloop.tools.httpx.post", return_value=_FakeContextDevResponse(200, body)) as post:
        response = tools._context_dev_search(
            {"query": "example", "limit": 1, "scrapeOptions": {"formats": ["markdown"]}}
        )

    sent = post.call_args.kwargs["json"]
    assert sent["markdownOptions"] == {"enabled": True}
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer ctx-test-key"
    assert response["data"]["web"][0]["markdown"] == "# Example"


def test_context_dev_keyless_refusal_surfaces_provider_message(monkeypatch):
    from ankaloop import tools

    _context_dev_env(monkeypatch)
    body = {
        "message": "Keyless requests cannot use markdownOptions.enabled.",
        "error_code": "KEYLESS_OPTION_REQUIRES_KEY",
    }
    with (
        patch("ankaloop.tools.httpx.post", return_value=_FakeContextDevResponse(401, body)),
        pytest.raises(tools.ToolExecutionError) as excinfo,
    ):
        tools._call_context_dev("/web/search", {"query": "x"})

    assert "HTTP 401" not in str(excinfo.value)
    assert "Keyless requests cannot use markdownOptions.enabled." in str(excinfo.value)


def test_context_dev_scrape_treats_failed_extraction_as_error(monkeypatch):
    from ankaloop import tools

    _context_dev_env(monkeypatch)
    body = {
        "url": "https://example.com/missing",
        "markdown": {
            "requested": True,
            "success": False,
            "data": None,
            "error_code": "NOT_FOUND",
            "message": "The page returned HTTP 404.",
        },
        "metadata": {},
    }
    with (
        patch("ankaloop.tools.httpx.post", return_value=_FakeContextDevResponse(200, body)),
        pytest.raises(tools.ToolExecutionError, match="HTTP 404"),
    ):
        tools._context_dev_scrape({"url": "https://example.com/missing"})


def test_context_dev_scrape_uses_shared_main_content_option(monkeypatch):
    from ankaloop import tools

    _context_dev_env(monkeypatch)
    body = {
        "url": "https://example.com",
        "markdown": {"requested": True, "success": True, "data": "# Example\n\nBody.", "code": "SUCCESS"},
        "metadata": {"title": "Example Domain"},
    }
    with patch("ankaloop.tools.httpx.post", return_value=_FakeContextDevResponse(200, body)) as post:
        response = tools._context_dev_scrape({"url": "https://example.com", "onlyMainContent": True})

    sent = post.call_args.kwargs["json"]
    assert sent["formats"] == {"markdown": True}
    assert sent["sharedParams"] == {"mainContentOnly": True}
    assert "mainContentOnly" not in sent
    assert response["data"]["markdown"].startswith("# Example")
    assert response["data"]["metadata"]["title"] == "Example Domain"


def test_context_dev_scrape_sends_explicit_main_content_flag(monkeypatch):
    """onlyMainContent=False must be sent, not dropped in favour of a server default."""
    from ankaloop import tools

    _context_dev_env(monkeypatch)
    body = {
        "url": "https://example.com",
        "markdown": {"requested": True, "success": True, "data": "# Example\n\nBody.", "code": "SUCCESS"},
        "metadata": {"title": "Example Domain"},
    }
    with patch("ankaloop.tools.httpx.post", return_value=_FakeContextDevResponse(200, body)) as post:
        tools._context_dev_scrape({"url": "https://example.com", "onlyMainContent": False})

    sent = post.call_args.kwargs["json"]
    assert sent["sharedParams"] == {"mainContentOnly": False}
    assert "mainContentOnly" not in sent


def test_web_search_tool_pinned_exa_with_domain_filter_uses_firecrawl(monkeypatch):
    """Exa cannot filter domains, so a pinned exa search hands off to Firecrawl."""
    from ankaloop import tools

    tool = WebSearchTool()
    _context_dev_env(monkeypatch)
    firecrawl_response = {
        "data": {"web": [{"title": "Python Docs", "url": "https://docs.python.org", "description": "Python"}]}
    }

    with (
        patch("ankaloop.tools._call_exa_tool") as exa_call,
        patch("ankaloop.tools._firecrawl_search", return_value=firecrawl_response) as firecrawl_call,
        patch("ankaloop.tools._context_dev_search") as context_dev_call,
    ):
        result = tool.execute(query="python", backend="exa", include_domains=["docs.python.org"])

    assert result.success
    assert result.metadata["backend"] == "firecrawl"
    assert "Python Docs" in result.content
    exa_call.assert_not_called()
    context_dev_call.assert_not_called()
    # The domain filter has to reach Firecrawl, or the handoff loses the constraint.
    assert firecrawl_call.call_args.args[0]["includeDomains"] == ["docs.python.org"]


def test_web_search_tool_falls_back_to_context_dev(monkeypatch):
    tool = WebSearchTool()
    _context_dev_env(monkeypatch)
    context_dev_response = {
        "data": {"web": [{"title": "Context Docs", "url": "https://docs.context.dev", "description": "Search API"}]}
    }

    with (
        patch("ankaloop.tools._call_exa_tool", side_effect=Exception("exa unavailable")),
        patch("ankaloop.tools._firecrawl_search", side_effect=Exception("firecrawl unavailable")),
        patch("ankaloop.tools._context_dev_search", return_value=context_dev_response) as context_dev_call,
    ):
        result = tool.execute(query="context dev", backend="auto")

    assert result.success
    assert "Context Docs" in result.content
    assert "https://docs.context.dev" in result.content
    assert "Fallback note: exa web search provider failed: exa unavailable" in result.content
    assert "Fallback note: firecrawl web search provider failed: firecrawl unavailable" in result.content
    assert result.metadata["backend"] == "context.dev"
    context_dev_call.assert_called_once()


def test_web_search_tool_notes_missing_content_when_keyless(monkeypatch):
    """fetch_content=True without a key must say the content was skipped."""
    tool = WebSearchTool()
    _context_dev_env(monkeypatch)
    context_dev_response = {
        "data": {"web": [{"title": "Context Docs", "url": "https://docs.context.dev", "description": "Search API"}]}
    }

    with (
        patch("ankaloop.tools._call_exa_tool", side_effect=Exception("exa unavailable")),
        patch("ankaloop.tools._firecrawl_search", side_effect=Exception("firecrawl unavailable")),
        patch("ankaloop.tools._context_dev_search", return_value=context_dev_response),
    ):
        result = tool.execute(query="context dev", backend="auto", fetch_content=True)

    assert result.success
    assert "CONTEXT_DEV_API_KEY" in result.content


def test_web_search_tool_omits_the_keyless_note_when_a_key_is_set(monkeypatch):
    tool = WebSearchTool()
    _context_dev_env(monkeypatch, key="ctx-test-key")
    context_dev_response = {
        "data": {"web": [{"title": "Context Docs", "url": "https://docs.context.dev", "description": "Search API"}]}
    }

    with (
        patch("ankaloop.tools._call_exa_tool", side_effect=Exception("exa unavailable")),
        patch("ankaloop.tools._firecrawl_search", side_effect=Exception("firecrawl unavailable")),
        patch("ankaloop.tools._context_dev_search", return_value=context_dev_response),
    ):
        result = tool.execute(query="context dev", backend="auto", fetch_content=True)

    assert result.success
    assert "CONTEXT_DEV_API_KEY" not in result.content


def test_web_search_tool_context_dev_backend_does_not_silently_fall_through(monkeypatch):
    tool = WebSearchTool()
    _context_dev_env(monkeypatch)

    with (
        patch("ankaloop.tools._call_exa_tool") as exa_call,
        patch("ankaloop.tools._firecrawl_search") as firecrawl_call,
        patch("ankaloop.tools._context_dev_search", side_effect=Exception("rate limited")),
    ):
        result = tool.execute(query="context dev", backend="context.dev")

    assert not result.success
    assert "context.dev web search provider failed" in (result.error or "")
    exa_call.assert_not_called()
    firecrawl_call.assert_not_called()


def test_web_fetch_tool_falls_back_to_context_dev(monkeypatch):
    tool = WebFetchTool()
    _context_dev_env(monkeypatch)
    context_dev_response = {"data": {"markdown": "# Example\n\nFetched body.", "metadata": {"title": "Example Page"}}}

    with (
        patch("ankaloop.tools._call_exa_tool", side_effect=Exception("exa unavailable")),
        patch("ankaloop.tools._firecrawl_scrape", side_effect=Exception("firecrawl unavailable")),
        patch("ankaloop.tools._context_dev_scrape", return_value=context_dev_response) as context_dev_call,
    ):
        result = tool.execute(url="https://example.com", backend="auto")

    assert result.success
    assert "Example Page" in result.content
    assert "Fetched body." in result.content
    assert result.metadata["backend"] == "context.dev"
    context_dev_call.assert_called_once()


class TestTodoTool:
    """Tests for TodoTool."""

    def test_read_empty(self):
        """Test reading empty todo list."""
        tool = TodoTool()
        result = tool.execute(action="read", _session_id="test")
        assert result.success
        assert "No todos" in result.content

    def test_write_and_read(self):
        """Test writing and reading todos."""
        tool = TodoTool()
        todos = [
            {"id": "1", "content": "First task", "status": "pending"},
            {"id": "2", "content": "Second task", "status": "in_progress"},
        ]
        result = tool.execute(action="write", todos=todos, _session_id="test")
        assert result.success

        result = tool.execute(action="read", _session_id="test")
        assert "First task" in result.content
        assert "Second task" in result.content

    def test_status_icons(self):
        """Test todos display correct status icons."""
        tool = TodoTool()
        todos = [
            {"id": "1", "content": "Pending", "status": "pending"},
            {"id": "2", "content": "Progress", "status": "in_progress"},
            {"id": "3", "content": "Done", "status": "completed"},
            {"id": "4", "content": "Cancelled", "status": "cancelled"},
        ]
        tool.execute(action="write", todos=todos, _session_id="test")
        result = tool.execute(action="read", _session_id="test")
        assert "⬜" in result.content
        assert "🔄" in result.content
        assert "✅" in result.content
        assert "❌" in result.content

    def test_invalid_action(self):
        """Test invalid action."""
        tool = TodoTool()
        result = tool.execute(action="invalid", _session_id="test")
        assert not result.success

    def test_duplicate_ids_rejected(self):
        """Test duplicate IDs are rejected."""
        tool = TodoTool()
        todos = [{"id": "1", "content": "A"}, {"id": "1", "content": "B"}]
        result = tool.execute(action="write", todos=todos, _session_id="test")
        assert not result.success

    def test_registered_in_registry(self):
        """Test todo tool is in default registry."""
        registry = get_tool_registry()
        assert "todo" in registry.list_tools()
        assert "web_search" in registry.list_tools()
        assert "web_fetch" in registry.list_tools()


class TestRunCoroutineInThread:
    """_run_coroutine_in_thread must never block the caller forever."""

    def test_returns_result(self):
        from ankaloop.tools import _run_coroutine_in_thread

        async def coro():
            return 42

        assert _run_coroutine_in_thread(coro()) == 42

    def test_propagates_exception(self):
        from ankaloop.tools import _run_coroutine_in_thread

        async def coro():
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            _run_coroutine_in_thread(coro())

    def test_join_timeout_raises_and_unblocks(self):
        from ankaloop.tools import ToolExecutionError, _run_coroutine_in_thread

        started = threading.Event()

        async def hung():
            started.set()
            await asyncio.sleep(60)

        begin = time.monotonic()
        with pytest.raises(ToolExecutionError, match="timed out"):
            _run_coroutine_in_thread(hung(), timeout=0.2)
        elapsed = time.monotonic() - begin
        assert elapsed < 5, "join timeout should unblock the caller quickly"
        assert started.is_set(), "worker coroutine should have started before timing out"
