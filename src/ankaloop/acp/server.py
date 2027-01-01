"""Serve AnkaLoop as an Agent Client Protocol (ACP) agent.

The ACP surface is a thin translation layer over :class:`EmbeddedClient`:
every ACP session maps to one embedded session, and every turn event the
runtime already publishes is forwarded to the client as a ``session/update``.
No conversation state lives here; the session store remains the source of
truth, which keeps ``session/load`` and live turns on the same replay path.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from acp import (
    PROTOCOL_VERSION,
    Agent,
    Client,
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PromptResponse,
    RequestError,
    run_agent,
)
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    AgentThoughtChunk,
    CloseSessionResponse,
    EmbeddedResource,
    ImageContentBlock,
    Implementation,
    ListSessionsResponse,
    PromptCapabilities,
    ResourceLink,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionInfo,
    SessionListCapabilities,
    SetSessionConfigOptionResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolKind,
    Usage,
    UsageUpdate,
    UserMessageChunk,
)
from rich.console import Console

from .. import __version__
from ..client.embedded import EmbeddedClient
from ..client.exceptions import SessionNotFoundError
from ..config import ChatConfig, load_config
from ..constants import CONFIG_DIR
from ..llm import REASONING_EFFORT_LEVELS, normalize_reasoning_effort
from ..runtime import TurnEvent
from ..session_store import SessionStore, SessionStoreError

if TYPE_CHECKING:
    from acp.schema import (
        AudioContentBlock,
        EmbeddedResourceContentBlock,
        ImageContentBlock,
        ResourceContentBlock,
    )
    from acp.schema import TextContentBlock as TextBlock

    from ..runtime import TurnHandle

    ContentBlock = (
        TextBlock | ImageContentBlock | AudioContentBlock | ResourceContentBlock | EmbeddedResourceContentBlock
    )

logger = logging.getLogger(__name__)


def _session_meta_path() -> Path:
    """ACP-only metadata (title, cwd, last use) for ``session/list``."""
    return CONFIG_DIR / "acp-sessions.json"


_EVENT_QUEUE_BYTES = 4 * 1024 * 1024
"""Per-turn event buffer; output is coalesced before it reaches the client."""

_TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
_TERMINAL_EVENT_TYPES = frozenset(f"turn.{status}" for status in _TERMINAL_STATUSES)

_FLUSH_INTERVAL = 0.1
"""Seconds between streaming flushes of buffered model output."""

_RELAY_DRAIN_TIMEOUT = 5.0
"""Seconds to let a finished turn's event relay deliver its remaining updates."""

_LOCK_MODULE = importlib.import_module("msvcrt" if os.name == "nt" else "fcntl")


def _lock_file(handle: Any) -> None:
    """Take an exclusive advisory lock on an open metadata file."""
    if os.name == "nt":  # pragma: no cover - exercised on Windows only
        handle.seek(0)
        _LOCK_MODULE.locking(handle.fileno(), _LOCK_MODULE.LK_LOCK, 1)
    else:
        _LOCK_MODULE.flock(handle.fileno(), _LOCK_MODULE.LOCK_EX)


def _unlock_file(handle: Any) -> None:
    """Release the advisory lock taken by :func:`_lock_file`."""
    if os.name == "nt":  # pragma: no cover - exercised on Windows only
        handle.seek(0)
        _LOCK_MODULE.locking(handle.fileno(), _LOCK_MODULE.LK_UNLCK, 1)
    else:
        _LOCK_MODULE.flock(handle.fileno(), _LOCK_MODULE.LOCK_UN)


@dataclass(slots=True)
class _SessionRecord:
    """One ACP session and the embedded session backing it."""

    cwd: str
    title: str | None = None
    updated_at: str | None = None
    # None inherits the global config; "auto" clears the provider's effort.
    reasoning_effort: str | None = None


class _PromptResponse(PromptResponse):
    """Prompt response that keeps ``usage`` for clients on older SDKs.

    ``agent-client-protocol`` 1.2 removed ``PromptResponse.usage`` in favor of
    ``usage_update.cumulativeUsage``. Clients such as T3 Code 0.1.x still read
    ``usage`` from the prompt result, while newer clients ignore the field.
    """

    usage: Usage | None = None

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        data = super().model_dump(*args, **kwargs)
        if self.usage is not None:
            data["usage"] = self.usage.model_dump(
                mode=kwargs.get("mode", "json"),
                by_alias=kwargs.get("by_alias", True),
                exclude_none=True,
            )
        return data


class _TurnStream:
    """Translate one turn's runtime events into ACP session updates."""

    def __init__(self, agent: ACPSessionAgent, session_id: str, handle: TurnHandle) -> None:
        self._agent = agent
        self._session_id = session_id
        # Subscribe synchronously right after submit so no event can slip past.
        self._queue = handle.subscribe(max_bytes=_EVENT_QUEUE_BYTES)
        self._handle = handle
        self._text: list[str] = []
        self._reasoning: list[str] = []
        self._input_tokens = 0
        self._output_tokens = 0
        self._cached_read_tokens = 0
        self._cached_write_tokens = 0
        self._latest_input_tokens = 0
        self._latest_output_tokens = 0
        self._context_window = 0
        self._reported_usage: tuple[int, int] | None = None
        self._last_flush = 0.0

    async def run(self) -> None:
        """Publish updates until the turn reaches a terminal state."""
        try:
            while True:
                event = await self._queue.get()
                await self.publish(event)
                if _is_terminal_event(event):
                    return
        finally:
            self._handle.unsubscribe(self._queue)
            take_dropped = getattr(self._queue, "take_dropped", None)
            if callable(take_dropped):
                dropped = take_dropped()
                if dropped:
                    logger.warning(
                        "ACP client for session %s fell behind; dropped %d delta events",
                        self._session_id,
                        dropped,
                    )
            with contextlib.suppress(Exception):
                await self.flush()

    async def publish(self, event: TurnEvent) -> None:
        """Translate one runtime event into ACP session updates."""
        if event.type == "message.chunk":
            self._text.append(str(event.data.get("content", "")))
            await self._flush_if_due()
        elif event.type == "message.reasoning":
            self._reasoning.append(str(event.data.get("content", "")))
            await self._flush_if_due()
        elif event.type.startswith("turn."):
            pass  # The final flush and the prompt response carry the outcome.
        elif event.type == "tool.call_start":
            await self.flush()
            name = str(event.data.get("tool_name", "tool"))
            await self._agent.send_update(
                self._session_id,
                ToolCallStart(
                    tool_call_id=_tool_call_id(event),
                    title=_tool_title(name, event.data.get("arguments")),
                    name=name,
                    kind=_tool_kind(name),
                    status="in_progress",
                    raw_input=event.data.get("arguments"),
                ),
            )
        elif event.type.startswith("tool.call_"):
            await self.flush()
            status: Literal["completed", "failed"]
            if event.type == "tool.call_complete":
                # A completed call can still be a failed tool invocation.
                succeeded = bool(event.data.get("success", True))
                status = "completed" if succeeded else "failed"
            else:
                status = "failed"
            # Progress updates omit title/name/kind: ACP treats absent fields as
            # unchanged, so the title from ToolCallStart stays visible.
            await self._agent.send_update(
                self._session_id,
                ToolCallProgress(
                    tool_call_id=_tool_call_id(event),
                    status=status,
                    raw_output=event.data.get("error") if status == "failed" else None,
                ),
            )
        elif event.type == "llm.usage":
            await self._publish_usage(event.data)

    async def _flush_if_due(self) -> None:
        """Stream buffered text at a steady pace instead of one chunk per delta."""
        if monotonic() - self._last_flush >= _FLUSH_INTERVAL:
            await self.flush()

    async def flush(self, *, text: bool = True, reasoning: bool = True) -> None:
        """Send buffered model output before any non-delta update."""
        # Reasoning first: the model thought before it answered.
        if reasoning and self._reasoning:
            content = "".join(self._reasoning)
            self._reasoning.clear()
            await self._agent.send_update(self._session_id, AgentThoughtChunk(content=TextContentBlock(text=content)))
        self._last_flush = monotonic()
        if text and self._text:
            content = "".join(self._text)
            self._text.clear()
            await self._agent.send_update(self._session_id, AgentMessageChunk(content=TextContentBlock(text=content)))

    async def _publish_usage(self, data: dict[str, Any]) -> None:
        """Report context occupancy and accumulate the turn's token usage."""
        input_tokens = data.get("input_tokens")
        output_tokens = data.get("output_tokens")
        if isinstance(input_tokens, int):
            self._latest_input_tokens = input_tokens
            self._input_tokens += input_tokens
        if isinstance(output_tokens, int):
            self._latest_output_tokens = output_tokens
            self._output_tokens += output_tokens
        else:
            # A provider that omitted output usage still filled the prompt context.
            self._latest_output_tokens = 0
        cached_read = data.get("cached_input_tokens")
        if isinstance(cached_read, int):
            self._cached_read_tokens += cached_read
        cached_write = data.get("cache_write_input_tokens")
        if isinstance(cached_write, int):
            self._cached_write_tokens += cached_write
        window = data.get("context_window")
        if isinstance(window, int):
            self._context_window = window
        used = self._latest_input_tokens + self._latest_output_tokens
        size = max(self._context_window, used)
        if used == 0 or (used, size) == self._reported_usage:
            return
        self._reported_usage = (used, size)
        await self._agent.send_update(self._session_id, UsageUpdate(used=used, size=size))

    @property
    def usage(self) -> Usage:
        """Token usage accumulated across every model call in the turn."""
        return Usage(
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            total_tokens=self._input_tokens + self._output_tokens,
            cached_read_tokens=self._cached_read_tokens or None,
            cached_write_tokens=self._cached_write_tokens or None,
        )


# The SDK declares ``Agent`` as a Protocol, so subclassing it to inherit the
# request decorators trips mypy's abstract check; at runtime nothing is abstract.
class ACPSessionAgent(Agent):  # type: ignore[abstract]
    """ACP agent that runs AnkaLoop's embedded client."""

    def __init__(self, *, agent_name: str | None = None, client: EmbeddedClient | None = None):
        self._agent_name = agent_name
        # stdout is the JSON-RPC transport, so agent diagnostics must go to stderr.
        self._client = client or EmbeddedClient(console=Console(stderr=True))
        self._conn: Client | None = None
        self._sessions: dict[str, _SessionRecord] = _load_session_meta()
        self._active: dict[str, TurnHandle] = {}
        self._cancel_requested: set[str] = set()

    def on_connect(self, conn: Client) -> None:
        """Remember the client connection used for session updates."""
        self._conn = conn

    # =========================================================================
    # Session lifecycle
    # =========================================================================

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: Any = None,
        client_info: Any = None,
        **kwargs: Any,
    ) -> InitializeResponse:
        """Advertise the capabilities this adapter implements."""
        del protocol_version, client_capabilities, client_info, kwargs
        return InitializeResponse(
            # Clients such as T3 Code request the ACP v2 preview first. They
            # fall back to v1 only when the agent answers with the version it
            # actually speaks, so never echo a higher client version.
            protocol_version=PROTOCOL_VERSION,
            agent_info=Implementation(name="ankaloop", title="AnkaLoop", version=__version__),
            agent_capabilities=AgentCapabilities(
                load_session=True,
                # Prompts reach the runtime as text, so image blocks are only placeholders.
                prompt_capabilities=PromptCapabilities(image=False, embedded_context=True),
                session_capabilities=SessionCapabilities(
                    list=SessionListCapabilities(),
                    close=SessionCloseCapabilities(),
                ),
            ),
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: Any = None,
        system_prompt: Any = None,
        config_options: Any = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        """Create an embedded session in the client's working directory."""
        del additional_directories, mcp_servers, system_prompt, config_options, kwargs
        session_id = uuid4().hex
        resolved_cwd = _normalize(cwd)
        await self._client.connect()
        await self._client.create_session(cwd=resolved_cwd, agent_name=self._agent_name, session_id=session_id)
        record = _SessionRecord(cwd=resolved_cwd, updated_at=_now())
        self._sessions[session_id] = record
        _save_session_meta(self._sessions)
        return NewSessionResponse(session_id=session_id, config_options=[_reasoning_config_option(record)])

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: Any = None,
        additional_directories: list[str] | None = None,
        system_prompt: Any = None,
        config_options: Any = None,
        **kwargs: Any,
    ) -> LoadSessionResponse | None:
        """Reattach to a stored session and replay its history to the client."""
        del mcp_servers, additional_directories, system_prompt, config_options, kwargs
        if not await self._attach(session_id, cwd):
            raise RequestError.resource_not_found(f"session {session_id}")
        await self._replay_history(session_id, self._client._sessions[session_id].agent.conversation_history)
        record = self._sessions[session_id]
        record.updated_at = _now()
        _save_session_meta(self._sessions)
        self._apply_reasoning_effort(session_id, record)
        return LoadSessionResponse(config_options=[_reasoning_config_option(record)])

    async def _replay_history(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """Replay a stored conversation as ACP updates for ``session/load``."""
        for message in messages:
            role = message.get("role")
            if role == "user":
                content = _strip_client_wrappers(_message_text(message.get("content")))
                if content:
                    await self.send_update(session_id, UserMessageChunk(content=TextContentBlock(text=content)))
            elif role == "assistant":
                content = _message_text(message.get("content"))
                if content:
                    await self.send_update(session_id, AgentMessageChunk(content=TextContentBlock(text=content)))
                for call in message.get("tool_calls") or []:
                    if not isinstance(call, dict):
                        continue
                    raw_function = call.get("function")
                    function: dict[str, Any] = raw_function if isinstance(raw_function, dict) else {}
                    name = str(function.get("name") or call.get("name") or "tool")
                    arguments = _tool_arguments(function.get("arguments", call.get("arguments")))
                    await self.send_update(
                        session_id,
                        ToolCallStart(
                            tool_call_id=str(call.get("id") or uuid4().hex),
                            title=_tool_title(name, arguments),
                            name=name,
                            kind=_tool_kind(name),
                            status="in_progress",
                            raw_input=arguments,
                        ),
                    )
            elif role == "tool":
                call_id = message.get("tool_call_id")
                if not isinstance(call_id, str) or not call_id:
                    continue
                content = _message_text(message.get("content"))
                await self.send_update(
                    session_id,
                    ToolCallProgress(
                        tool_call_id=call_id,
                        status="completed",
                        raw_output=content or None,
                    ),
                )

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        archived: Any = None,
        **kwargs: Any,
    ) -> ListSessionsResponse:
        """List ACP sessions that still have a stored transcript."""
        del cursor, archived, kwargs
        # Other server processes may have recorded sessions since startup.
        for session_id, record in _load_session_meta().items():
            current = self._sessions.get(session_id)
            if current is None or (record.updated_at or "") > (current.updated_at or ""):
                self._sessions[session_id] = record
        root = _normalize(cwd) if cwd else None
        sessions = []
        for session_id, record in sorted(
            self._sessions.items(), key=lambda item: item[1].updated_at or "", reverse=True
        ):
            resolved_cwd = _normalize(record.cwd)
            if root is not None and resolved_cwd != root:
                continue
            if not (_session_meta_path().parent / "sessions" / f"{session_id}.json").exists():
                continue
            sessions.append(
                SessionInfo(
                    session_id=session_id,
                    cwd=resolved_cwd,
                    title=record.title,
                    updated_at=record.updated_at,
                )
            )
        return ListSessionsResponse(sessions=sessions)

    async def prompt(
        self,
        session_id: str,
        prompt: list[ContentBlock],
        **kwargs: Any,
    ) -> PromptResponse:
        """Run one turn and stream it to the client."""
        del kwargs
        # Drop a stale cancel from an earlier turn before this one can be cancelled.
        self._cancel_requested.discard(session_id)
        record = self._sessions.get(session_id)
        if record is None or not await self._attach(session_id, record.cwd):
            raise RequestError.invalid_params({"sessionId": session_id})
        self._apply_reasoning_effort(session_id, record)
        content = _prompt_text(prompt)
        title = _title_from(content)
        # Older sessions persisted a title taken from client instruction tags or
        # from the T3 Code tool notice.
        if title and (not record.title or record.title.startswith("<") or record.title.startswith("[T3 Code:")):
            record.title = title
        record.updated_at = _now()
        _save_session_meta(self._sessions)

        handle = await self._client.services.session_service.submit(
            self._client._sessions[session_id].agent,
            content,
            work_dir=Path(record.cwd),
            stream=True,
            show_progress=False,
        )
        self._active[session_id] = handle
        stream = _TurnStream(self, session_id, handle)
        relay = asyncio.create_task(stream.run())
        relay.add_done_callback(_consume_exception)
        try:
            if session_id in self._cancel_requested:
                # `session/cancel` arrived before the handle became active.
                await handle.cancel()
            await handle.wait()
        except asyncio.CancelledError:
            # `session/cancel` arrives as a notification; only that turns into
            # a cancelled response, while shutdown still propagates.
            task = asyncio.current_task()
            if not self._cancel_requested or task is None or task.uncancel() > 0:
                await _finish(relay)
                raise
            await _drain(relay)
            return _PromptResponse(stop_reason="cancelled", usage=stream.usage)
        except Exception as exc:
            logger.info("ACP turn failed for session %s: %s", session_id, exc)
            await _drain(relay)
            await self.send_update(session_id, AgentMessageChunk(content=TextContentBlock(text=f"\nError: {exc}")))
            return _PromptResponse(stop_reason="refusal", usage=stream.usage)
        finally:
            self._active.pop(session_id, None)
        await _drain(relay)
        if session_id in self._cancel_requested:
            return _PromptResponse(stop_reason="cancelled", usage=stream.usage)
        return _PromptResponse(stop_reason="end_turn", usage=stream.usage)

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> SetSessionConfigOptionResponse:
        """Apply a per-session configuration change from the client."""
        del kwargs
        if config_id != "reasoning_effort":
            raise RequestError.invalid_params({"configId": config_id})
        record = self._sessions.get(session_id)
        if record is None or not await self._attach(session_id, record.cwd):
            raise RequestError.invalid_params({"sessionId": session_id})
        if not isinstance(value, str):
            raise RequestError.invalid_params({"configId": config_id, "value": value})
        try:
            selected = normalize_reasoning_effort(value) or "auto"
        except ValueError as exc:
            raise RequestError.invalid_params({"configId": config_id, "value": value}) from exc
        try:
            allowed = set(_reasoning_effort_values(load_config().chat))
        except Exception:  # pragma: no cover - config failures surface on the turn
            logger.debug("Could not load reasoning effort options", exc_info=True)
            allowed = set(REASONING_EFFORT_LEVELS)
        if selected not in allowed:
            raise RequestError.invalid_params({"configId": config_id, "value": value, "allowed": sorted(allowed)})
        record.reasoning_effort = selected
        record.updated_at = _now()
        _save_session_meta(self._sessions)
        self._apply_reasoning_effort(session_id, record)
        return SetSessionConfigOptionResponse(config_options=[_reasoning_config_option(record)])

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        """Stop the session's active turn; its prompt answers ``cancelled``."""
        del kwargs
        self._cancel_requested.add(session_id)
        handle = self._active.get(session_id)
        if handle is not None:
            await handle.cancel()

    async def close_session(self, session_id: str, **kwargs: Any) -> CloseSessionResponse:
        """Release a session's live resources without deleting its transcript."""
        del kwargs
        handle = self._active.get(session_id)
        if handle is not None and not handle.done:
            self._cancel_requested.add(session_id)
            await handle.cancel()
        if session_id in self._client._sessions:
            with contextlib.suppress(SessionNotFoundError):
                await self._client.delete_session(session_id)
        return CloseSessionResponse()

    async def close(self) -> None:
        """Release every embedded session."""
        await self._client.close()

    # =========================================================================
    # Helpers
    # =========================================================================

    async def send_update(self, session_id: str, update: Any) -> None:
        """Send one ``session/update`` notification to the connected client."""
        if self._conn is None:
            return
        await self._conn.session_update(session_id, update)

    def _apply_reasoning_effort(self, session_id: str, record: _SessionRecord) -> None:
        """Bind the session's effort override to its embedded agent."""
        embedded = self._client._sessions.get(session_id)
        if embedded is not None:
            embedded.agent.reasoning_effort_override = record.reasoning_effort

    async def _attach(self, session_id: str, cwd: str | None) -> bool:
        """Bind an embedded session to a stored transcript, or reuse it."""
        if session_id in self._client._sessions:
            return True
        try:
            stored = SessionStore(_session_meta_path().parent / "sessions", session_id).load()
        except SessionStoreError:
            logger.warning("Could not load stored ACP session %s", session_id, exc_info=True)
            return False
        if stored is None:
            return False
        record = self._sessions.get(session_id)
        if record is None:
            record = _SessionRecord(cwd=_normalize(cwd or str(Path.cwd())))
            self._sessions[session_id] = record
        elif not Path(record.cwd).is_absolute():
            record.cwd = _normalize(record.cwd)
        await self._client.connect()
        await self._client.create_session(cwd=record.cwd, agent_name=self._agent_name, session_id=session_id)
        return True


def _is_terminal_event(event: TurnEvent) -> bool:
    """Return whether a stream event marks the turn's end."""
    if event.status is not None and event.status.value in _TERMINAL_STATUSES:
        return True
    if event.type in _TERMINAL_EVENT_TYPES:
        return True
    status = event.data.get("turn_status")
    return event.type.startswith("turn.") and isinstance(status, str) and status in _TERMINAL_STATUSES


async def _finish(relay: asyncio.Task[None]) -> None:
    """Stop the relay and wait for it to unwind."""
    if not relay.done():
        relay.cancel()
    await asyncio.gather(relay, return_exceptions=True)


async def _drain(relay: asyncio.Task[None]) -> None:
    """Wait for a finished turn's relay to deliver queued updates, with a bound."""
    if relay.done():
        await asyncio.gather(relay, return_exceptions=True)
        return
    try:
        await asyncio.wait_for(asyncio.shield(relay), timeout=_RELAY_DRAIN_TIMEOUT)
    except TimeoutError:
        logger.warning("Timed out waiting for ACP turn relay to deliver updates")
        await _finish(relay)
    except asyncio.CancelledError:
        await _finish(relay)
        raise
    except Exception:
        # The relay's done callback already observed its exception; the turn
        # outcome itself comes from the handle.
        pass


def _consume_exception(task: asyncio.Task[Any]) -> None:
    """Mark a relay's exception as observed; the prompt reports the turn."""
    if not task.cancelled():
        task.exception()


def _prompt_text(prompt: list[ContentBlock]) -> str:
    """Flatten ACP content blocks into the text one turn receives."""
    parts: list[str] = []
    for block in prompt:
        if isinstance(block, TextContentBlock):
            parts.append(block.text)
        elif isinstance(block, ResourceLink):
            parts.append(f"[{block.name}]({block.uri})")
        elif isinstance(block, ImageContentBlock):
            parts.append(f"[image {block.mime_type}]")
        elif isinstance(block, EmbeddedResource):
            resource = block.resource
            text = getattr(resource, "text", None)
            uri = getattr(resource, "uri", "")
            parts.append(text if isinstance(text, str) else f"[resource {uri}]")
        else:
            parts.append(f"[{getattr(block, 'type', 'content')}]")
    return "\n\n".join(part for part in parts if part)


def _message_text(content: Any) -> str:
    """Extract text from a stored conversation message."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


def _tool_arguments(value: Any) -> Any:
    """Decode stored JSON tool arguments, leaving already-structured values alone."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _tool_call_id(event: TurnEvent) -> str:
    return str(event.data.get("tool_id") or uuid4().hex)


def _tool_kind(name: str) -> ToolKind:
    """Map an AnkaLoop tool name to the ACP tool kind clients render."""
    lower = name.lower()
    if any(token in lower for token in ("read", "cat", "view")):
        return "read"
    if any(token in lower for token in ("write", "edit", "patch", "apply")):
        return "edit"
    if any(token in lower for token in ("delete", "remove", "rm")):
        return "delete"
    if any(token in lower for token in ("grep", "search", "glob", "find")):
        return "search"
    if any(token in lower for token in ("bash", "shell", "exec", "run", "command")):
        return "execute"
    if "fetch" in lower or "web" in lower:
        return "fetch"
    if "think" in lower:
        return "think"
    return "other"


def _tool_title(name: str, arguments: Any) -> str:
    """Show the most useful argument as the tool call title."""
    if isinstance(arguments, dict):
        for key in ("command", "path", "file_path", "pattern", "query", "description"):
            value = arguments.get(key)
            if isinstance(value, str) and value:
                return value
    return name


_REASONING_EFFORT_LABELS = {
    "none": "None",
    "minimal": "Minimal",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "xhigh": "XHigh",
    "max": "Max",
    "auto": "Auto (provider default)",
}


_REASONING_EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

_CLIENT_CONTEXT_TAGS = ("t3_code_instructions", "runtime_info", "pull_request_linking")
_T3_NOTICE = re.compile(r"^\[T3 Code:[^\]]*\]\s*", re.IGNORECASE)
_T3_FEEDBACK_LINE = re.compile(r"\n?Use `t3_feedback` only when the user asks you to send T3 feedback\.\s*$")


def _reasoning_effort_values(chat: ChatConfig | None) -> list[str]:
    """Return the effort values the active provider accepts."""
    configured = list(chat.reasoning_effort_options or []) if chat else []
    values: list[str] = []
    for raw in configured:
        try:
            value = normalize_reasoning_effort(raw)
        except ValueError:
            continue
        if value is not None and value not in values:
            values.append(value)
    if not values:
        values = list(_REASONING_EFFORT_ORDER)
    values.append("auto")
    return values


def _session_reasoning_effort(record: _SessionRecord, chat: ChatConfig | None, values: list[str]) -> str:
    """Return the effort this session will actually use."""
    candidate = record.reasoning_effort
    if candidate is None:
        raw = chat.reasoning_effort if chat else None
        if raw:
            try:
                candidate = normalize_reasoning_effort(raw) or "auto"
            except ValueError:
                candidate = None
    if candidate not in values:
        return "auto"
    return candidate


def _reasoning_config_option(record: _SessionRecord) -> SessionConfigOptionSelect:
    """Describe the session's reasoning effort for ACP clients."""
    try:
        chat = load_config().chat
    except Exception:  # pragma: no cover - config failures surface on the turn
        logger.debug("Could not load reasoning effort options", exc_info=True)
        chat = None
    values = _reasoning_effort_values(chat)
    current = _session_reasoning_effort(record, chat, values)
    return SessionConfigOptionSelect(
        type="select",
        id="reasoning_effort",
        name="Reasoning effort",
        description="Reasoning effort for this session; Auto uses the provider default.",
        current_value=current,
        category="thought_level",
        options=[
            SessionConfigSelectOption(value=value, name=_REASONING_EFFORT_LABELS.get(value, value.title()))
            for value in values
        ],
    )


def _strip_client_wrappers(content: str) -> str:
    """Remove client instruction and context blocks from a user message."""
    text = content.strip()
    # Some clients wrap the real request in a tag next to their instructions.
    match = re.search(r"<user_request>(.*?)</user_request>", text, re.IGNORECASE | re.DOTALL)
    if match:
        text = match.group(1).strip()
    else:
        for tag in _CLIENT_CONTEXT_TAGS:
            text = re.sub(rf"<{tag}\b.*?</{tag}>", "", text, flags=re.IGNORECASE | re.DOTALL)
        text = _T3_FEEDBACK_LINE.sub("", text).strip()
        # Otherwise skip leading wire-instruction tags such as
        # ``<t3_code_instructions>...</t3_code_instructions>``.
        while text.startswith("<"):
            close = text.find("</")
            end = text.find(">", close)
            if close < 0 or end < 0:
                break
            text = text[end + 1 :].strip()
    # T3 Code prefixes messages sent through its tools with a bracketed
    # notice that is not part of the user's request.
    return _T3_NOTICE.sub("", text).strip()


def _title_from(content: str) -> str:
    """Derive a short session title from the first prompt."""
    first = " ".join(_strip_client_wrappers(content).split())
    return first if len(first) <= 60 else first[:57] + "..."


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def _normalize(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def _load_session_meta() -> dict[str, _SessionRecord]:
    """Load ACP session metadata, ignoring a corrupt file."""
    try:
        data = json.loads(_session_meta_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    records: dict[str, _SessionRecord] = {}
    if not isinstance(data, dict):
        return records
    for session_id, value in data.items():
        if isinstance(value, dict) and isinstance(value.get("cwd"), str):
            reasoning_effort = value.get("reasoning_effort")
            records[session_id] = _SessionRecord(
                cwd=value["cwd"],
                title=value.get("title"),
                updated_at=value.get("updated_at"),
                reasoning_effort=reasoning_effort if isinstance(reasoning_effort, str) else None,
            )
    return records


def _save_session_meta(sessions: dict[str, _SessionRecord]) -> None:
    """Persist ACP session metadata, merging records written by other servers.

    Editor clients can run several ACP server processes at once, one per
    session. A plain atomic replace would drop sessions another process saved
    after this process loaded the file, so merge under an exclusive lock.
    """
    path = _session_meta_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+", encoding="utf-8") as lock:
        _lock_file(lock)
        try:
            merged = _load_session_meta()
            for session_id, record in sessions.items():
                current = merged.get(session_id)
                if current is None or (record.updated_at or "") >= (current.updated_at or ""):
                    merged[session_id] = record
            payload = {
                session_id: {
                    "cwd": record.cwd,
                    "title": record.title,
                    "updated_at": record.updated_at,
                    "reasoning_effort": record.reasoning_effort,
                }
                for session_id, record in merged.items()
            }
            temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temporary.replace(path)
        finally:
            _unlock_file(lock)


async def run_acp_agent(*, agent_name: str | None = None) -> None:
    """Serve ACP over stdio until the client disconnects."""
    # stdout is the JSON-RPC transport; the tool-progress UI must not write to it.
    from .. import ui

    ui.console = Console(stderr=True)
    agent = ACPSessionAgent(agent_name=agent_name)  # type: ignore[abstract]
    try:
        await run_agent(agent)
    finally:
        await agent.close()
