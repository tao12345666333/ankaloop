# AMCP Client-Server Architecture Design

> **Version**: 1.0.0
> **Created**: 2026-01-07
> **Status**: Draft

## Overview

This document describes the Client-Server (C/S) architecture for AMCP, enabling remote control, multiple client types (CLI, Web, Desktop, Mobile), and better separation of concerns.

## Goals

1. **Decouple UI from Core Logic**: Allow the agent engine to run independently of any specific UI
2. **Enable Remote Access**: Control AMCP from different machines or devices
3. **Support Multiple Clients**: CLI, Web UI, Desktop App, Mobile App
4. **Maintain CLI Compatibility**: Existing `amcp` commands continue to work seamlessly
5. **Leverage Existing Infrastructure**: Build on the existing agent runtime and event system

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         AMCP Client-Server Architecture                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   CLIENTS                                                                    │
│   ─────────────────────────────────────────────────────────────────────     │
│                                                                              │
│   ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                      │
│   │  CLI Client  │  │  Web Client  │  │Desktop Client│                      │
│   │ anka attach  │  │  (React/Vue) │  │  (Tauri)     │                      │
│   └──────┬───────┘  └──────┬───────┘  └──────┬───────┘                      │
│          │                 │                 │                              │
│          └─────────────────┴────────┬────────┘                              │
│                                     │                                        │
│   TRANSPORT LAYER                   │                                        │
│   ─────────────────────────────────────────────────────────────────────     │
│                      ┌──────────────▼──────────────┐                        │
│                      │      Protocol Options       │                        │
│                      │  ────────────────────────   │                        │
│                      │  • HTTP REST API (primary)  │                        │
│                      │  • WebSocket (streaming)    │                        │
│                      │  • SSE (server events)      │                        │
│                      └──────────────┬──────────────┘                        │
│                                     │                                        │
│   SERVER                            │                                        │
│   ─────────────────────────────────────────────────────────────────────     │
│                      ┌──────────────▼──────────────┐                        │
│                      │       AMCP Server           │                        │
│                      │  ────────────────────────   │                        │
│                      │  ┌────────────────────────┐ │                        │
│                      │  │    Session Manager     │ │                        │
│                      │  │  • Multi-client support│ │                        │
│                      │  │  • Session persistence │ │                        │
│                      │  └────────────────────────┘ │                        │
│                      │              │              │                        │
│                      │  ┌───────────▼────────────┐ │                        │
│                      │  │     Agent Engine       │ │                        │
│                      │  │  • Prompt processing   │ │                        │
│                      │  │  • Tool execution      │ │                        │
│                      │  │  • Response streaming  │ │                        │
│                      │  └────────────────────────┘ │                        │
│                      │              │              │                        │
│                      │  ┌───────────▼────────────┐ │                        │
│                      │  │    Core Components     │ │                        │
│                      │  │  • ToolRegistry        │ │                        │
│                      │  │  • MCP Client          │ │                        │
│                      │  │  • EventBus            │ │                        │
│                      │  │  • HooksManager        │ │                        │
│                      │  │  • MessageQueue        │ │                        │
│                      │  └────────────────────────┘ │                        │
│                      └─────────────────────────────┘                        │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## API Specification

### Base URL

```
http://{host}:{port}/api/v1
```

Default: `http://localhost:8080/api/v1`

### Authentication

Initial implementation: No authentication (local use only)

Future: API key or token-based authentication for remote access

### Endpoints

#### Health & Info

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Server health check |
| GET | `/info` | Server and agent information |

#### Sessions

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/sessions` | Create a new session |
| GET | `/sessions` | List all sessions |
| GET | `/sessions/{id}` | Get session details |
| DELETE | `/sessions/{id}` | Delete a session |
| POST | `/sessions/{id}/prompt` | Send a prompt to the session |
| POST | `/sessions/{id}/cancel` | Cancel current operation |

#### Events (SSE)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/events` | Global event stream |
| GET | `/sessions/{id}/events` | Session-specific event stream |

#### Tools

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/tools` | List available tools |
| POST | `/tools/{name}/execute` | Execute a tool directly |

#### Agents

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/agents` | List available agents |
| GET | `/agents/{name}` | Get agent details |

### WebSocket API

#### Connection

```
ws://{host}:{port}/ws?session_id={session_id}
```

#### Message Format

All WebSocket messages follow this structure:

```json
{
  "type": "request|response|event|error",
  "id": "unique-message-id",
  "timestamp": "2026-01-07T12:00:00Z",
  "payload": { ... }
}
```

#### Message Types

**Client → Server:**

```json
// Prompt
{
  "type": "request",
  "id": "msg-123",
  "payload": {
    "action": "prompt",
    "content": "Help me refactor this code",
    "session_id": "session-abc"
  }
}

// Cancel
{
  "type": "request",
  "id": "msg-124",
  "payload": {
    "action": "cancel",
    "session_id": "session-abc"
  }
}
```

**Server → Client:**

```json
// Text response (streaming)
{
  "type": "response",
  "id": "msg-123",
  "payload": {
    "kind": "text",
    "content": "I'll help you refactor...",
    "done": false
  }
}

// Tool call
{
  "type": "event",
  "payload": {
    "kind": "tool_call",
    "tool_name": "read_file",
    "arguments": {"path": "/src/main.py"},
    "session_id": "session-abc"
  }
}

// Tool result
{
  "type": "event",
  "payload": {
    "kind": "tool_result",
    "tool_name": "read_file",
    "result": "file content...",
    "success": true
  }
}

// Completion
{
  "type": "response",
  "id": "msg-123",
  "payload": {
    "kind": "complete",
    "usage": {
      "prompt_tokens": 1234,
      "completion_tokens": 567
    }
  }
}
```

## Data Models

### Session

```python
class Session(BaseModel):
    id: str
    created_at: datetime
    updated_at: datetime
    cwd: str                    # Working directory
    agent_name: str             # Agent being used
    status: SessionStatus       # idle, busy, cancelled
    message_count: int
    token_usage: TokenUsage
```

### SessionStatus

```python
class SessionStatus(str, Enum):
    IDLE = "idle"
    BUSY = "busy"
    CANCELLED = "cancelled"
    ERROR = "error"
```

### PromptRequest

```python
class PromptRequest(BaseModel):
    content: str
    priority: MessagePriority = MessagePriority.NORMAL
    stream: bool = True
```

### PromptResponse

```python
class PromptResponse(BaseModel):
    session_id: str
    message_id: str
    status: str  # "streaming" | "complete" | "error"
```

### Event

```python
class ServerEvent(BaseModel):
    type: EventType
    session_id: str | None
    timestamp: datetime
    payload: dict[str, Any]
```

### EventType

```python
class EventType(str, Enum):
    # Session events
    SESSION_CREATED = "session.created"
    SESSION_DELETED = "session.deleted"
    SESSION_STATUS_CHANGED = "session.status_changed"

    # Message events
    MESSAGE_START = "message.start"
    MESSAGE_CHUNK = "message.chunk"
    MESSAGE_COMPLETE = "message.complete"
    MESSAGE_ERROR = "message.error"

    # Tool events
    TOOL_CALL_START = "tool.call_start"
    TOOL_CALL_COMPLETE = "tool.call_complete"
    TOOL_CALL_ERROR = "tool.call_error"

    # Agent events
    AGENT_THINKING = "agent.thinking"
    AGENT_IDLE = "agent.idle"
```

## Implementation Plan

### Phase 1: Server Core (Week 1) ✅ COMPLETED

**Goal**: Basic HTTP server with session management

**Status**: ✅ Completed on 2026-01-07

**Implemented**:
1. ✅ Created `src/ankaloop/server/` module structure
2. ✅ Implemented FastAPI application with basic routes
3. ✅ Implemented session manager with async support
4. ✅ Added `anka serve` command with host/port options
5. ✅ Added `anka attach <url>` command for CLI client
6. ✅ Added health, info, and status endpoints
7. ✅ Added session CRUD operations with streaming support
8. ✅ Added tools and agents list endpoints
9. ✅ Added WebSocket handler framework
10. ✅ Added SSE event stream framework
11. ✅ Added 20 unit tests (all passing)

**Deliverables**:
- ✅ `anka serve [--port] [--host] [--work-dir]` command
- ✅ `anka attach <url> [--session] [--work-dir]` command
- ✅ `/api/v1/health`, `/api/v1/info` endpoints
- ✅ Session management endpoints (`/api/v1/sessions/*`)
- ✅ Tool listing endpoints (`/api/v1/tools/*`)
- ✅ Agent listing endpoints (`/api/v1/agents/*`)
- ✅ OpenAPI documentation at `/docs`

### Phase 2: Streaming & Events (Week 2) ✅ COMPLETE

**Goal**: Real-time communication

**Status**: Completed on 2026-01-08

**Tasks**:
1. ✅ Implement SSE event stream (basic framework done in Phase 1)
2. ✅ Implement WebSocket handler (basic framework done in Phase 1)
3. ✅ Add connection status display (show connected clients per session)
   - Added `/api/v1/connections` endpoint
   - Added connection stats to `/api/v1/status`
   - `ConnectionManager.get_connection_stats()` method
4. ✅ Create EventBridge for tool/agent event broadcasting
   - `event_bridge.py` with emit methods for tool/agent events
   - Integration with SessionManager for status events
5. ✅ Add streaming prompt responses with full EventBus integration
   - Modified `BaseLLMClient` to support `stream_callback` parameter
   - `OpenAIClient` now streams tokens via callback
   - Agent emits `message.chunk` events during streaming
6. ✅ Broadcast tool execution events in real-time
   - Agent emits `tool.call_start`, `tool.call_complete`, `tool.call_error` events
   - SessionManager bridges events to EventBridge
   - Events broadcast to WebSocket/SSE clients
7. ✅ Real-time collaboration sync - notify other clients when one sends a prompt
   - Added `EventType.PROMPT_RECEIVED`, `PROMPT_STARTED`, `PROMPT_QUEUED`, `PROMPT_REJECTED` events
   - `EventBridge.emit_prompt_received()` notifies all clients about incoming prompts
   - `EventBridge.emit_prompt_started()` notifies when processing begins
   - Prompt preview truncated to 100 chars for privacy
8. ✅ Conflict handling - queue/reject strategy for concurrent prompts
   - Added `ConflictStrategy` enum with `QUEUE` and `REJECT` options
   - `PromptRequest.conflict_strategy` field (default: `QUEUE`)
   - When session is busy with `REJECT` strategy: returns HTTP 409 Conflict
   - When session is busy with `QUEUE` strategy: queues message (default behavior)
   - Events emitted for both queued and rejected prompts

**Deliverables**:
- ✅ SSE endpoint for events (`/api/v1/events`, `/api/v1/sessions/{id}/events`)
- ✅ WebSocket support for interactive sessions (`/ws`)
- ✅ Connection status display (`/api/v1/connections`)
- ✅ Real-time tool execution feedback
- ✅ Streaming LLM responses via callbacks
- ✅ Collaboration sync events (prompt received/started/queued/rejected)
- ✅ Conflict handling with configurable strategy (queue/reject)

### Phase 3: CLI Client SDK (Week 3) ✅ COMPLETED

**Goal**: Formal client SDK for connecting to remote servers

**Status**: ✅ Completed on 2026-01-08

**Implemented**:
1. ✅ Created `src/ankaloop/client/` module structure
   ```
   src/ankaloop/client/
   ├── __init__.py        # Main AMCPClient class and exports (11KB)
   ├── base.py            # Abstract client interface, ResponseChunk (6KB)
   ├── exceptions.py      # Client exceptions (ConnectionError, SessionError, etc.) (5KB)
   ├── http_client.py     # HTTP REST client with streaming (15KB)
   ├── ws_client.py       # WebSocket client for real-time (13KB)
   ├── session.py         # ClientSession wrapper (6KB)
   └── embedded.py        # Embedded mode (local agent) (13KB)
   ```

2. ✅ Implemented `AMCPClient` class
   ```python
   from ankaloop.client import AMCPClient

   # For Python applications (async)
   async with AMCPClient("http://localhost:8080") as client:
       # Create session
       session = await client.create_session(cwd="/my/project")

       # Send prompt and stream response
       async for chunk in await session.prompt_stream("Help me refactor this"):
           print(chunk.content, end="")

       # Get full response
       response = await session.prompt_full("What did you do?")
   ```

3. ✅ Implemented WebSocket client for real-time interaction
   ```python
   from ankaloop.client import WebSocketClient

   async with WebSocketClient("http://localhost:8080", session_id="my-session") as ws:
       await ws.send_prompt("Hello")
       async for chunk in ws.prompt_stream("What can you do?"):
           if chunk.done:
               break
           print(chunk.content, end="")
   ```

4. ✅ `anka attach` command with new features
   - Uses synchronous httpx for CLI stability (avoids event loop issues)
   - Added `/tools` command - list available tools
   - Added `/agents` command - list available agents
   - Improved streaming with tool call indicators
   - Note: Async SDK available for Python applications

5. ✅ Supported embedded vs remote mode switching
   ```python
   # Auto-detect mode
   client = AMCPClient.auto()  # Uses embedded if no server

   # Or explicit
   client = AMCPClient.embedded()  # Direct agent, no server needed
   client = AMCPClient.remote("http://...")  # Via server
   ```

**Deliverables**:
- ✅ `ankaloop.client` module with full API coverage (~68KB total)
- ✅ `AMCPClient` class for Python applications
- ✅ `HTTPClient` for REST API access with retry logic
- ✅ `WebSocketClient` for streaming
- ✅ `EmbeddedClient` for local mode
- ✅ `ClientSession` wrapper for high-level API
- ✅ `anka attach` with new `/tools` and `/agents` commands

**Tests Added**:
- ✅ `tests/test_client.py` - 35 tests covering:
  - Exception classes (`TestExceptions`)
  - ResponseChunk creation and representation (`TestResponseChunk`)
  - AMCPClient mode detection (`TestAMCPClient`)
  - HTTPClient creation and URL normalization (`TestHTTPClient`)
  - EmbeddedClient session CRUD (`TestEmbeddedClient`)
  - ClientSession wrapper functionality (`TestClientSession`)
  - Full workflow integration tests (`TestClientIntegration`)

---

### Phase 4: Protocol Unification & Documentation (Week 4) ✅ COMPLETED

**Goal**: Unified experience across protocols with complete documentation

**Status**: ✅ Completed on 2026-01-08

**Implemented**:
1. ✅ Unified event model in `ankaloop.server.models` shared by HTTP, WebSocket, and SSE transports
2. ✅ Event bridges and streaming adapters in `ankaloop.server.event_bridge`, `ankaloop.server.websocket`, and
   `ankaloop.server.turn_stream`
3. ✅ TypeScript type generation
   - Created `scripts/generate_types.py`
   - Supports both npx-based and manual generation
   - Usage: `python scripts/generate_types.py --server http://localhost:8080`
4. ✅ API documentation
   - `docs/api/README.md` - Full API reference with examples
   - HTTP REST, WebSocket, and SSE documentation
   - Error codes and SDK usage examples

**Deliverables**:
- ✅ OpenAPI spec at `/openapi.json`
- ✅ TypeScript type generation script (`scripts/generate_types.py`)
- ✅ API documentation in `docs/api/`
- ✅ Unified server event model and error handling in `ankaloop.server`

**Tests**:
- ✅ `tests/test_server.py` and `tests/test_client.py` cover HTTP, WebSocket, and SSE behavior

---

### Phase 5: Authentication & Security (Future)

**Goal**: Secure remote access

**Status**: 🔲 Planned

**Tasks**:
1. 🔲 Add API key authentication
   ```toml
   # ~/.config/amcp/config.toml
   [server.auth]
   enabled = true
   api_key = "amcp_xxxxxxxxxxxx"
   ```

2. 🔲 Add JWT token support for web clients
3. 🔲 Implement rate limiting
4. 🔲 Add TLS/HTTPS support
5. 🔲 Session isolation and permissions

---

### Phase 6: Web & Desktop Clients (Future)

**Goal**: Rich UI clients

**Status**: 🔲 Planned

**Potential Clients**:
1. **Web UI** (React/Vue)
   - Dashboard for session management
   - Interactive chat interface
   - Tool execution visualization

2. **Desktop App** (Tauri)
   - Native desktop experience
   - System tray integration
   - Keyboard shortcuts

3. **VS Code Extension**
   - Side panel for AMCP
   - Inline code suggestions
   - Tool execution in editor

4. **Mobile App** (React Native/Flutter)
   - Basic session management
   - Push notifications for events

## Directory Structure

```
src/ankaloop/
├── __init__.py
├── cli.py                     # CLI entry (modified)
├── agent.py                   # Agent core (unchanged)
│
├── server/                    # NEW: Server module
│   ├── __init__.py
│   ├── app.py                # FastAPI application
│   ├── config.py             # Server configuration
│   ├── session_manager.py    # Session management
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── health.py         # Health endpoints
│   │   ├── sessions.py       # Session endpoints
│   │   ├── tools.py          # Tool endpoints
│   │   └── agents.py         # Agent endpoints
│   ├── websocket.py          # WebSocket handler
│   ├── events.py             # SSE event stream
│   └── models.py             # API models
│
├── client/                    # NEW: Client SDK
│   ├── __init__.py
│   ├── base.py               # Base client interface
│   ├── http_client.py        # HTTP REST client
│   ├── ws_client.py          # WebSocket client
│   └── embedded.py           # Embedded mode (current behavior)
│
└── ... (existing modules unchanged)
```

## CLI Commands

### New Commands

```bash
# Start server in headless mode
anka serve [--port 8080] [--host 0.0.0.0]

# Connect to running server
anka attach <url> [--session <id>]

# Example usage
anka serve --port 8080
anka attach http://localhost:8080 --session my-session
```

### Modified Commands

```bash
# Default behavior: embedded mode (unchanged)
amcp "help me with this code"

# Explicit mode selection
anka --mode embedded "help me"     # Force embedded
anka --mode remote --server http://... "help me"  # Force remote
```

## Configuration

### Server Configuration

```toml
# ~/.config/amcp/config.toml
[server]
host = "127.0.0.1"
port = 8080

[server.cors]
enabled = true
allow_origins = ["http://localhost:*", "http://127.0.0.1:*", "tauri://localhost"]

[server.auth]
enabled = false
api_key = ""
```

### Client Configuration

```toml
# ~/.config/amcp/config.toml
[client]
default_server = "http://localhost:8080"
timeout = 30
retry_attempts = 3
```

## Security Considerations

1. **Local-only by default**: Server binds to `127.0.0.1` by default
2. **CORS**: Strict CORS policy for web clients
3. **Authentication**: API key support for remote access (Phase 4+)
4. **TLS**: HTTPS support for production deployments

## Compatibility

### Backward Compatibility

- All existing `amcp` commands work unchanged
- Runtime configuration is loaded from `~/.config/amcp/config.toml`

### Forward Compatibility

- API versioning (`/api/v1`) for future changes
- Extensible message format for new event types
- Plugin system for custom endpoints

## Testing Strategy

1. **Unit Tests**: Server components, session manager, models
2. **Integration Tests**: API endpoints, WebSocket communication
3. **E2E Tests**: CLI client ↔ Server interaction
4. **Load Tests**: Multiple concurrent clients

## Success Metrics

1. Server starts in < 500ms
2. API response time < 50ms (non-streaming)
3. WebSocket latency < 10ms
4. Support 10+ concurrent sessions
5. 100% backward compatibility with existing CLI

## References

- [OpenCode Architecture](https://github.com/sst/opencode)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [WebSocket Best Practices](https://websockets.readthedocs.io/)
