"""Capability-safe tool-call normalization and execution."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
import queue
import signal
import tempfile
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from .config import AnkaloopConfig, Server
from .mcp_client import call_mcp_tool, list_mcp_tools
from .mcp_discovery import (
    MCP_TOOL_SEARCH_TOOL_NAME,
    build_mcp_tool_candidates,
    rank_mcp_tools,
    selected_mcp_servers,
)
from .mcp_naming import is_mcp_tool_name, tier_override_for
from .task import TaskManager, TaskTool
from .tools import (
    MAX_BASH_OUTPUT_CHARS,
    ToolRegistry,
    ToolResult,
    collapse_carriage_returns,
    truncate_middle,
)
from .tracing import current_span, set_attributes
from .tracing import semconv as sc

logger = logging.getLogger(__name__)

_BASH_LOG_DIR = Path(tempfile.gettempdir()) / "ankaloop-bash"
_bash_log_counter = itertools.count(1)


def _new_bash_log_path() -> Path:
    """A fresh file that receives one bash call's stdout and stderr."""
    _BASH_LOG_DIR.mkdir(parents=True, exist_ok=True)
    return _BASH_LOG_DIR / f"run-{os.getpid()}-{next(_bash_log_counter)}.log"


def _process_group_members(pgid: int) -> list[int]:
    """Pids in process group ``pgid`` (Linux ``/proc``; empty when unavailable)."""
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    members: list[int] = []
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        # The comm field can hold spaces and parentheses; the fields after it
        # are state, ppid, pgrp, ...
        fields = stat.rsplit(")", 1)[-1].split()
        if len(fields) > 2 and fields[2] == str(pgid):
            members.append(int(entry.name))
    return members


def _ignores_sigint(pid: int) -> bool:
    """Whether ``pid`` ignores SIGINT, which is how a shell marks a background job.

    POSIX: a non-interactive shell starts asynchronous commands (``cmd &``)
    with SIGINT ignored, and an ignored disposition survives exec.
    """
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return False
    for line in status.splitlines():
        if line.startswith("SigIgn:"):
            try:
                return bool(int(line.split()[1], 16) & (1 << (signal.SIGINT - 1)))
            except (IndexError, ValueError):
                return False
    return False


class _BoundedDaemonExecutor:
    """Small daemon worker pool for synchronous tools that cannot be cancelled."""

    def __init__(self, max_workers: int = 8, max_pending: int = 64) -> None:
        self._jobs: queue.Queue[
            tuple[
                asyncio.AbstractEventLoop,
                asyncio.Future[ToolResult],
                Callable[[], ToolResult],
            ]
        ] = queue.Queue(maxsize=max_pending)
        for index in range(max_workers):
            threading.Thread(
                target=self._worker,
                name=f"ankaloop-sync-tool-{index}",
                daemon=True,
            ).start()

    def submit(self, operation: Callable[[], ToolResult]) -> asyncio.Future[ToolResult]:
        """Queue an operation without blocking the event loop."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[ToolResult] = loop.create_future()
        try:
            self._jobs.put_nowait((loop, future, operation))
        except queue.Full:
            future.set_result(
                ToolResult(
                    success=False,
                    content="",
                    error="Synchronous tool executor is saturated",
                )
            )
        return future

    def _worker(self) -> None:
        while True:
            loop, future, operation = self._jobs.get()
            try:
                if future.done():
                    continue
                result = operation()
            except BaseException as exc:
                self._notify(loop, future, error=exc)
            else:
                self._notify(loop, future, result=result)
            finally:
                self._jobs.task_done()

    @staticmethod
    def _notify(
        loop: asyncio.AbstractEventLoop,
        future: asyncio.Future[ToolResult],
        *,
        result: ToolResult | None = None,
        error: BaseException | None = None,
    ) -> None:
        def complete() -> None:
            if future.done():
                return
            if error is not None:
                future.set_exception(error)
            else:
                assert result is not None
                future.set_result(result)

        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(complete)


_sync_executor: _BoundedDaemonExecutor | None = None
_sync_executor_lock = threading.Lock()


def _get_sync_executor() -> _BoundedDaemonExecutor:
    """Lazily create the bounded executor shared by synchronous tools."""
    global _sync_executor
    if _sync_executor is None:
        with _sync_executor_lock:
            if _sync_executor is None:
                _sync_executor = _BoundedDaemonExecutor()
    return _sync_executor


class ToolCallProtocolError(Exception):
    """Raised for provider tool-call structures that cannot be repaired."""

    def __init__(self, message: str, tool_calls: Any | None = None) -> None:
        super().__init__(message)
        self.tool_calls = tool_calls


class ToolPermissionError(Exception):
    """Raised when a tool call is outside the effective capability."""


class WorkspaceBoundaryError(Exception):
    """Raised when a tool attempts to escape its runtime workspace."""


@dataclass(frozen=True)
class ToolExecutionContext:
    """Trusted runtime context unavailable for model modification."""

    session_id: str
    workspace_root: Path
    turn_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "workspace_root", self.workspace_root.expanduser().resolve())

    def resolve_path(self, value: str) -> Path:
        """Resolve a model path and reject workspace escapes."""
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = self.workspace_root / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.workspace_root):
            raise WorkspaceBoundaryError(f"Path is outside workspace: {value}")
        return resolved


@dataclass(frozen=True)
class ToolCapability:
    """Effective allowlist shared by tool display and execution."""

    configured_tools: frozenset[str] | None
    excluded_tools: frozenset[str]
    can_delegate: bool

    @classmethod
    def from_spec(
        cls,
        tools: list[str] | None,
        exclude_tools: list[str] | None,
        can_delegate: bool,
    ) -> ToolCapability:
        """Build a capability from resolved agent configuration."""
        return cls(
            configured_tools=frozenset(tools) if tools is not None else None,
            excluded_tools=frozenset(exclude_tools or []),
            can_delegate=can_delegate,
        )

    def allows(self, tool_name: str) -> bool:
        """Return whether this capability allows a named tool."""
        if tool_name in self.excluded_tools:
            return False
        if tool_name == "task" and not self.can_delegate:
            return False
        return self.configured_tools is None or tool_name in self.configured_tools


@dataclass(frozen=True)
class NormalizedToolCall:
    """Provider tool call normalized for validation and dispatch."""

    id: str
    name: str
    raw_arguments: str
    arguments: dict[str, Any] | None
    argument_error: str | None = None
    extra_content: dict[str, Any] | None = None


def normalize_tool_calls(tool_calls: Any) -> list[NormalizedToolCall]:
    """Normalize provider tool calls and classify repairable argument errors."""
    if not isinstance(tool_calls, list):
        raise ToolCallProtocolError("Provider tool_calls must be a list", tool_calls=tool_calls)

    normalized: list[NormalizedToolCall] = []
    seen_ids: set[str] = set()
    for index, call in enumerate(tool_calls):
        if not isinstance(call, dict):
            raise ToolCallProtocolError(f"Tool call {index} must be an object")
        call_id = call.get("id")
        name = call.get("name")
        if not isinstance(call_id, str) or not call_id.strip():
            raise ToolCallProtocolError(f"Tool call {index} is missing a valid ID")
        if call_id in seen_ids:
            raise ToolCallProtocolError(f"Duplicate tool call ID: {call_id}", tool_calls=tool_calls)
        seen_ids.add(call_id)
        if not isinstance(name, str) or not name.strip():
            raise ToolCallProtocolError(f"Tool call {call_id} is missing a valid name")

        raw = call.get("arguments", "{}")
        if raw is None:
            raw = "{}"
        if isinstance(raw, dict):
            arguments = raw
            raw_arguments = json.dumps(raw, ensure_ascii=False)
            error = None
        elif isinstance(raw, str):
            raw_arguments = raw or "{}"
            try:
                parsed = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                arguments = None
                error = f"Invalid JSON arguments: {exc.msg}"
            else:
                if not isinstance(parsed, dict):
                    arguments = None
                    error = "Tool arguments must be a JSON object"
                else:
                    arguments = parsed
                    error = None
        else:
            raw_arguments = json.dumps(raw, ensure_ascii=False)
            arguments = None
            error = "Tool arguments must be a JSON object"

        normalized.append(
            NormalizedToolCall(
                id=call_id,
                name=name,
                raw_arguments=raw_arguments,
                arguments=arguments,
                argument_error=error,
                extra_content=call.get("extra_content") if isinstance(call.get("extra_content"), dict) else None,
            )
        )
    return normalized


class ToolExecutor:
    """Execute allowed built-in and MCP tools within a trusted workspace."""

    def __init__(
        self,
        *,
        context: ToolExecutionContext,
        capability: ToolCapability,
        exposed_tools: set[str],
        registry: ToolRegistry,
        mcp_registry: dict[str, tuple[str, str]],
        config: AnkaloopConfig,
        task_manager: TaskManager | None = None,
        mcp_lister: Callable[[Server], Awaitable[list[dict[str, Any]]]] | None = None,
    ):
        self.context = context
        self.capability = capability
        self.exposed_tools = exposed_tools
        self.registry = registry
        self.mcp_registry = mcp_registry
        self.config = config
        self.task_manager = task_manager
        self.mcp_lister = mcp_lister or list_mcp_tools

    async def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Validate permission and execute one tool asynchronously."""
        if name not in self.exposed_tools or not self.capability.allows(name):
            raise ToolPermissionError(f"Tool '{name}' is not authorized for this turn")

        arguments = self.prepare_model_arguments(name, arguments)
        args = self._bind_arguments(name, arguments)
        if name == MCP_TOOL_SEARCH_TOOL_NAME:
            return await self._execute_search_mcp_tools(args)
        if is_mcp_tool_name(name):
            return await self._execute_mcp(name, args)
        if name == "task":
            if self.task_manager is None:
                return ToolResult(success=False, content="", error="Task manager is not configured")
            content = await TaskTool(
                manager=self.task_manager,
                session_id=self.context.session_id,
                work_dir=self.context.workspace_root,
            ).execute(**args)
            return ToolResult(success=True, content=content)
        if name == "bash":
            return await self._execute_bash(args)
        return await self._execute_sync_tool(name, args)

    async def _execute_sync_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run a thread-backed tool and briefly settle it after cancellation.

        Python cannot stop a thread that has already entered synchronous tool
        code. The settle deadline gives a normal tool time to reach a terminal
        state without allowing one stuck worker to block session cancellation
        forever. A worker that exceeds the deadline is detached and logged.
        """
        task = _get_sync_executor().submit(
            partial(self.registry.execute_tool, name, **arguments),
        )
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError as cancelled:
            timeout = self.config.chat.sync_tool_settle_timeout_seconds if self.config.chat is not None else 2.0
            deadline = asyncio.get_running_loop().time() + max(timeout, 0.0)
            while not task.done():
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
                except asyncio.CancelledError:
                    continue
                except TimeoutError:
                    break
                except Exception:
                    break
            if task.done() and not task.cancelled():
                with contextlib.suppress(Exception):
                    task.result()
            elif not task.done():
                logger.error(
                    "Synchronous tool %s exceeded the %.2fs cancellation settle deadline "
                    "for turn %s; cancelling it before execution when possible",
                    name,
                    max(timeout, 0.0),
                    self.context.turn_id,
                )
                task.cancel()
            raise cancelled

    def prepare_model_arguments(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Canonicalize model input before hooks or trusted runtime binding."""
        if is_mcp_tool_name(name):
            return dict(arguments)
        prepared = self.registry.prepare_model_arguments(name, arguments)
        if name == "todo":
            prepared.pop("_session_id", None)
        return prepared

    def _resolve_read_path(self, value: str) -> Path:
        """Resolve a read path against configured read roots or the workspace."""
        roots = self.config.chat.read_roots if self.config.chat else None
        if roots is None:
            return self.context.resolve_path(value)

        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = self.context.workspace_root / candidate
        resolved = candidate.resolve()

        allowed_roots: list[Path] = []
        for root in roots:
            root_path = Path(root).expanduser()
            if not root_path.is_absolute():
                root_path = self.context.workspace_root / root_path
            allowed_roots.append(root_path.resolve())

        if not any(resolved.is_relative_to(root) for root in allowed_roots):
            raise WorkspaceBoundaryError(f"Path is outside configured read_roots: {value}")
        return resolved

    def _bind_arguments(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        args = dict(arguments)
        if name == "read_file" and isinstance(args.get("path"), str):
            args["path"] = str(self._resolve_read_path(args["path"]))
            if args.get("max_lines") is None:
                default_max_lines = self.config.chat.default_max_lines if self.config.chat else None
                if default_max_lines is not None and default_max_lines > 0:
                    args["max_lines"] = default_max_lines
        elif name == "write_file" and isinstance(args.get("path"), str):
            args["path"] = str(self.context.resolve_path(args["path"]))
        elif name == "grep":
            paths = args.get("paths")
            if paths is None:
                args["paths"] = [str(self.context.workspace_root)]
            elif isinstance(paths, list):
                args["paths"] = [str(self.context.resolve_path(path)) for path in paths]
        elif name == "apply_patch":
            args["_workspace_root"] = self.context.workspace_root
        elif name == "bash":
            args.pop("cwd", None)
        elif name == "memory":
            args["project_root"] = str(self.context.workspace_root)
        elif name == "todo":
            args["_session_id"] = self.context.session_id
        return args

    async def _execute_search_mcp_tools(self, arguments: dict[str, Any]) -> ToolResult:
        query = arguments.get("query", "")
        if query is None:
            query = ""
        server_arg = arguments.get("server")
        limit = arguments.get("limit", 8)
        if not isinstance(query, str):
            return ToolResult(success=False, content="", error="query must be a string")
        if server_arg is not None and not isinstance(server_arg, str):
            return ToolResult(success=False, content="", error="server must be a string")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 20:
            return ToolResult(success=False, content="", error="limit must be an integer between 1 and 20")

        selected_servers = selected_mcp_servers(self.config)
        if not selected_servers:
            return ToolResult(success=False, content="", error="No MCP servers are configured or enabled.")

        server_match: str | None = None
        if server_arg and server_arg.strip():
            requested = server_arg.strip()
            server_match = next(
                (name for name in selected_servers if name.lower() == requested.lower()),
                None,
            )
            if server_match is None:
                return ToolResult(
                    success=False,
                    content="",
                    error=(
                        f"Unknown or disabled MCP server '{server_arg}'. "
                        f"Available servers: {', '.join(selected_servers)}"
                    ),
                )

        results = await asyncio.gather(
            *(self.mcp_lister(self.config.servers[name]) for name in selected_servers),
            return_exceptions=True,
        )
        server_tools: dict[str, list[dict[str, Any]]] = {}
        failures: list[str] = []
        for name, result in zip(selected_servers, results, strict=True):
            if isinstance(result, BaseException):
                failures.append(f"{name} ({type(result).__name__}: {result})")
                continue
            server_tools[name] = result

        tier_overrides = self.config.context.tool_tiers if self.config.context else {}

        def allows(alias: str) -> bool:
            if not self.capability.allows(alias):
                return False
            return tier_override_for(alias, tier_overrides) != "hidden"

        candidates = build_mcp_tool_candidates(
            server_tools,
            allows=allows,
            reserved_names=self.registry.list_tools(),
        )
        if not candidates:
            detail = f" Failed servers: {'; '.join(failures)}" if failures else ""
            return ToolResult(
                success=False,
                content="",
                error=f"No MCP tools are available from the enabled servers.{detail}",
            )

        selected, total, matched_query = rank_mcp_tools(
            candidates,
            query=query,
            server=server_match,
            limit=limit,
        )
        lines: list[str] = []
        if query.strip() and not matched_query:
            lines.append(f"No exact keyword match for '{query.strip()}'; showing available MCP tools instead.")
        if selected:
            scope = f" from server '{server_match}'" if server_match else ""
            if query.strip() and matched_query:
                lines.append(f"Activated {len(selected)} MCP tool(s) for '{query.strip()}'{scope}:")
            else:
                lines.append(f"Activated {len(selected)} MCP tool(s){scope}:")
            for candidate in selected:
                summary = " ".join(candidate.description.split())
                if len(summary) > 200:
                    summary = summary[:197].rstrip() + "..."
                detail = f": {summary}" if summary else ""
                lines.append(f"- {candidate.alias}{detail}")
            lines.append(
                "These tools are now callable on your next step with their full parameter schemas. "
                f"Call {MCP_TOOL_SEARCH_TOOL_NAME} again to activate more tools."
            )
            if total > len(selected):
                lines.append(f"Showing {len(selected)} of {total} matching tools in scope")
        else:
            lines.append("No MCP tools are available for this request.")
        if failures:
            lines.append("MCP servers that failed to respond: " + "; ".join(failures))

        activated = [
            {
                "name": candidate.alias,
                "spec": candidate.spec,
                "server": candidate.server,
                "tool": candidate.tool_name,
            }
            for candidate in selected
        ]
        return ToolResult(
            success=True,
            content="\n".join(lines),
            metadata={"activated_mcp_tools": activated, "mcp_failures": failures},
        )

    async def _execute_mcp(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        server_name, inner_name = self.mcp_registry.get(name, (None, None))
        if not server_name or not inner_name:
            return ToolResult(success=False, content="", error=f"Unknown MCP tool {name}")
        server = self.config.servers.get(server_name)
        if server is None:
            return ToolResult(success=False, content="", error=f"Unknown MCP server {server_name}")
        set_attributes(
            current_span(),
            {sc.GEN_AI_TOOL_TYPE: sc.TOOL_TYPE_EXTENSION, sc.ANKALOOP_MCP_SERVER: server_name},
        )
        response = await call_mcp_tool(server, inner_name, arguments)
        parts = [item.get("text", "") for item in response.get("content", []) or [] if item.get("type") == "text"]
        content = "\n\n".join(parts) or json.dumps(response, ensure_ascii=False)
        if response.get("is_error"):
            return ToolResult(
                success=False,
                content=content,
                error=content,
                metadata={"response": response},
            )
        return ToolResult(success=True, content=content, metadata={"response": response})

    async def _execute_bash(self, arguments: dict[str, Any]) -> ToolResult:
        command = arguments.get("command")
        timeout = arguments.get("timeout", 30)
        if not isinstance(command, str):
            return ToolResult(success=False, content="", error="Bash command must be a string")
        if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout < 1 or timeout > 600:
            return ToolResult(success=False, content="", error="Bash timeout must be between 1 and 600")

        # stdout and stderr go to a file, not a pipe: a job the command put in
        # the background (`server > log 2>&1 &`) inherits the descriptor and
        # may keep writing after the shell exits. With a pipe the call would
        # block until its timeout on that descriptor and the job would die of
        # SIGPIPE when the read end is closed.
        log_path = _new_bash_log_path()
        try:
            with open(log_path, "wb") as sink:
                process = await asyncio.create_subprocess_shell(
                    command,
                    cwd=str(self.context.workspace_root),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=sink,
                    stderr=sink,
                    start_new_session=True,
                )
            timed_out = False
            kept_background = False
            try:
                await asyncio.wait_for(process.wait(), timeout=timeout)
            except TimeoutError:
                timed_out = True
                kept_background = await self._stop_foreground(process)
            except asyncio.CancelledError:
                await self._terminate_process(process)
                raise
            # A snapshot: background jobs may still be appending to the file.
            output = log_path.read_text(encoding="utf-8", errors="replace")
        finally:
            with contextlib.suppress(OSError):
                log_path.unlink()

        full_path: str | None = None
        if len(output) > MAX_BASH_OUTPUT_CHARS:
            try:
                snapshot = log_path.with_suffix(".full.log")
                snapshot.write_text(output, encoding="utf-8")
                full_path = str(snapshot)
            except OSError:
                full_path = None
        content, truncated = truncate_middle(
            collapse_carriage_returns(output), MAX_BASH_OUTPUT_CHARS, full_path=full_path
        )
        metadata: dict[str, Any] = {
            "command": command,
            "exit_code": process.returncode,
            "cwd": str(self.context.workspace_root),
            "truncated": truncated,
            "timed_out": timed_out,
        }
        if full_path:
            metadata["full_output_path"] = full_path
        if timed_out:
            background = (
                "Background jobs it started (cmd > log 2>&1 &) keep running. "
                if kept_background
                else "Background jobs it started may have been stopped too, so check any you still need. "
            )
            return ToolResult(
                success=False,
                content=content,
                metadata=metadata,
                error=(
                    f"Command timed out after {timeout} seconds; the foreground command was stopped. "
                    f"{background}Re-run with a larger timeout (seconds), or start the long step "
                    "in the background and read its log."
                ),
            )
        return ToolResult(
            success=process.returncode == 0,
            content=content,
            metadata=metadata,
            error=None if process.returncode == 0 else f"Command exited with code {process.returncode}",
        )

    @staticmethod
    async def _stop_foreground(process: asyncio.subprocess.Process, grace: float = 2.0) -> bool:
        """Stop the foreground command and leave jobs the shell backgrounded running.

        SIGINT goes to the whole process group: a non-interactive shell starts
        ``cmd &`` jobs with SIGINT ignored, and an ignored disposition survives
        exec, so background jobs keep running while the foreground command and
        the shell stop. Anything left of the foreground is SIGKILLed.

        Returns False when the signals cannot tell the two apart: a process
        that inherited SIGINT ignored (it was started as a background job)
        passes that disposition to every child, so the whole group is stopped.
        """
        pgid = process.pid
        distinguish = not _ignores_sigint(os.getpid())
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGINT if distinguish else signal.SIGTERM)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=grace)
        for pid in _process_group_members(pgid):
            if distinguish and _ignores_sigint(pid):
                continue
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=grace)
        return distinguish

    @staticmethod
    async def _terminate_process(process: asyncio.subprocess.Process) -> None:
        if process.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(process.wait(), timeout=2)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
