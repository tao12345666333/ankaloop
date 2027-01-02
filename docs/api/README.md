# AnkaLoop API Reference

> **Base URL**: `http://localhost:8080/api/v1`
> **OpenAPI Spec**: `/openapi.json` (interactive docs at `/docs`)

This document describes the AnkaLoop Server HTTP REST API, WebSocket API, and SSE event
streams. Response examples show the payload shapes; version strings are illustrative, and
`/health` reports the running server's version.

## Table of Contents

- [Authentication](#authentication)
- [HTTP REST API](#http-rest-api)
  - [Health & Info](#health--info)
  - [Sessions](#sessions)
  - [Tools](#tools)
  - [Agents](#agents)
  - [Events (SSE)](#events-sse)
- [WebSocket API](#websocket-api)
- [Error Handling](#error-handling)
- [SDK Usage](#sdk-usage)
- [Rate Limiting and CORS](#rate-limiting-and-cors)

---

## Authentication

Authentication is disabled by default and listens on loopback (`127.0.0.1`). Enable it with
an API key in the server config:

```toml
[server.auth]
enabled = true
api_key = "replace-with-a-secret"
```

or start the server with `anka serve --api-key ...` (or `ANKA_API_KEY=...`). Binding to a
non-loopback host requires authentication to be enabled.

When enabled, every `/api/v1/` route except `/api/v1/health` requires one of:

- `Authorization: Bearer <api_key>`
- `X-API-Key: <api_key>`

The WebSocket handshake at `/ws` requires the same header; an invalid or missing key closes
the connection with code `1008`.

Missing or wrong credentials return:

```json
{
  "error": "Invalid or missing API key",
  "code": "UNAUTHORIZED"
}
```

with status `401` and `WWW-Authenticate: Bearer`.

The server does not terminate TLS itself. Put it behind a TLS reverse proxy when exposing it
beyond loopback.

---

## HTTP REST API

### Health & Info

#### GET `/health`

Check server health. This route does not require authentication.

**Response** `200 OK`:
```json
{
  "healthy": true,
  "version": "0.20.0",
  "uptime_seconds": 3600.5
}
```

#### GET `/info`

Get server information and capabilities.

**Response** `200 OK`:
```json
{
  "name": "ankaloop-server",
  "version": "0.20.0",
  "protocol_version": "1.0",
  "capabilities": ["sessions", "streaming", "websocket", "sse", "tools", "agents"],
  "agents": ["coder", "explorer", "planner", "focused_coder"],
  "tools_count": 15
}
```

#### GET `/status`

Get detailed server status including session and connection counts.

**Response** `200 OK`:
```json
{
  "timestamp": "2026-01-08T12:00:00.000000",
  "version": "0.20.0",
  "uptime_seconds": 3600.5,
  "sessions": {
    "total": 2,
    "busy": 1,
    "idle": 1,
    "max": 100
  },
  "connections": {
    "global_connections": 1,
    "session_connections": {"a1b2c3d4": 1},
    "total_sessions_with_clients": 1,
    "total_connections": 2
  },
  "config": {
    "host": "127.0.0.1",
    "port": 8080,
    "work_dir": "/path/to/project"
  }
}
```

#### GET `/connections`

Get WebSocket connection counts (`timestamp`, `global_connections`,
`session_connections`, `total_sessions_with_clients`, `total_connections`).

---

### Sessions

#### POST `/sessions`

Create a new session. Request body is optional.

**Request Body**:
```json
{
  "cwd": "/path/to/project",
  "agent_name": "coder",
  "session_id": "my-session"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `cwd` | string | No | Working directory for the session |
| `agent_name` | string | No | Agent to use (defaults to the server's `default_agent`) |
| `session_id` | string | No | Request a specific session ID |

**Response** `200 OK`:
```json
{
  "id": "a1b2c3d4",
  "created_at": "2026-01-08T12:00:00Z",
  "updated_at": "2026-01-08T12:00:00Z",
  "cwd": "/path/to/project",
  "agent_name": "coder",
  "status": "idle",
  "message_count": 0,
  "token_usage": {
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0
  },
  "queued_count": 0
}
```

Session `status` is one of `idle`, `busy`, `cancelled`, or `error`.

**Errors**:
- `409` when the requested `session_id` already exists (`SESSION_ALREADY_EXISTS`)
- `429` when `max_sessions` is reached (`MAX_SESSIONS_REACHED`)

#### GET `/sessions`

List all active sessions.

**Response** `200 OK`:
```json
{
  "sessions": [
    {
      "id": "a1b2c3d4",
      "created_at": "2026-01-08T12:00:00Z",
      "updated_at": "2026-01-08T12:30:00Z",
      "cwd": "/path/to/project",
      "agent_name": "coder",
      "status": "idle",
      "message_count": 10,
      "token_usage": {
        "prompt_tokens": 5000,
        "completion_tokens": 2000,
        "total_tokens": 7000
      },
      "queued_count": 0
    }
  ],
  "total": 1
}
```

#### GET `/sessions/{session_id}`

Get details for a specific session.

*Path Parameters*:
| Parameter | Type | Description |
|-----------|------|-------------|
| `session_id` | string | Session ID |

**Response** `200 OK`: Session object (same as above)

**Response** `404 Not Found`:
```json
{
  "detail": {
    "error": "Session not found: a1b2c3d4",
    "code": "SESSION_NOT_FOUND"
  }
}
```

#### DELETE `/sessions/{session_id}`

Delete a session.

**Response** `200 OK`:
```json
{
  "status": "deleted",
  "session_id": "a1b2c3d4"
}
```

#### POST `/sessions/{session_id}/prompt`

Send a prompt to a session and wait for the final response. For incremental output, use
`/prompt/stream`.

**Request Body**:
```json
{
  "content": "What is in this screenshot?",
  "images": [
    {"data": "<base64-encoded PNG>", "mime_type": "image/png"}
  ],
  "priority": "normal",
  "conflict_strategy": "queue"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `content` | string | Yes | Prompt content; leading slash commands are routed by the interaction layer |
| `images` | array | No | Inline images (`data` base64; optional `mime_type`, inferred from the data when omitted; PNG, JPEG, GIF or WebP, up to 8 MB each and 8 per message). Requires a model with image input (see [Image input](#image-input)) |
| `priority` | string | No | `low`, `normal` (default), `high`, or `urgent` |
| `conflict_strategy` | string | No | `queue` (default) or `reject` when the session is busy |
| `stream` | boolean | No | Accepted by the model (default `true`); this endpoint still returns the final response |
| `channel` | string | No | Origin channel (for example `cli` or `telegram`) |
| `metadata` | object | No | Optional channel metadata |

**Response** `200 OK`:
```json
{
  "session_id": "a1b2c3d4",
  "message_id": "msg-0123456789ab",
  "status": "complete",
  "position": null,
  "response": "I'll help you refactor...",
  "reasoning_content": null,
  "command": null,
  "new_session_id": null,
  "trace_id": null
}
```

`status` is one of:

- `complete` — the turn finished; `response` holds the final answer.
- `queued` — the session was busy and the prompt was queued; `position` is its 1-based queue
  position.
- `handled` — the prompt was a slash command handled by the interaction layer; `command`
  holds the command event type and `response` any command output. Switching or creating a
  session sets `session_id` (and `new_session_id` for `/new`).

`reasoning_content` carries the model's reasoning trace when it is exposed separately; it is
`null` when the model produced no reasoning or when `[chat] reasoning_as_content = true` folds
reasoning into `response`. `trace_id` is the turn's hex trace ID when tracing is enabled.

**Response** `409 Conflict` (busy session with `conflict_strategy="reject"`):
```json
{
  "detail": {
    "error": "Session is busy, prompt rejected",
    "code": "SESSION_BUSY",
    "session_id": "a1b2c3d4"
  }
}
```

#### POST `/sessions/{session_id}/prompt/stream`

Submit a runtime-owned turn and receive newline-delimited JSON frames as output is produced.
The response has media type `application/x-ndjson`. HTTP disconnect only stops the relay; the
turn keeps running, and the returned `turn_id` can be queried with the turn status endpoint.

**Request Body**: same fields as `POST /sessions/{session_id}/prompt`.

```jsonl
{"type":"start","turn_id":"turn-123","session_id":"a1b2c3d4","status":"running"}
{"type":"reasoning","turn_id":"turn-123","content":"Let me look at the code first..."}
{"type":"chunk","turn_id":"turn-123","content":"I'll help "}
{"type":"tool","turn_id":"turn-123","event":"call_start","tool_name":"read_file"}
{"type":"chunk","turn_id":"turn-123","content":"you refactor..."}
{"type":"complete","turn_id":"turn-123","status":"completed"}
```

Shared frame types are `start`, `reasoning`, `chunk`, `tool`, `stream.dropped`, `ping`,
`error`, and `complete`. The `start` frame's `status` is the turn status (`queued` or
`running`). `reasoning` frames carry the model's reasoning trace on their own channel;
`chunk` frames carry answer content only. `tool` frames have an `event` of `call_start`,
`call_complete`, or `call_error` plus tool details.

Delta frames are coalesced: adjacent `chunk` and `reasoning` fragments are joined and written
at most once every ~16 ms, and buffered content is always written before a `tool` frame and
before the terminal frame.

If a consumer falls far enough behind that the server discards delta frames, the stream
carries a `stream.dropped` frame with the number of delta frames discarded since the previous
one, and the turn keeps running:

```jsonl
{"type":"stream.dropped","turn_id":"turn-123","count":42}
```

When a turn produces no events for `stream_keepalive_seconds` (default 15 s), the stream emits
a keepalive frame:

```jsonl
{"type":"ping","turn_id":"turn-123"}
```

Terminal failure and cancellation frames use the same shape:

```jsonl
{"type":"error","turn_id":"turn-123","error":"...","code":"TURN_CANCELLED","retryable":false,"details":{}}
```

Consumers should ignore unknown frame types. The Python client maps these frames to
`ResponseChunk` objects; `HTTPClient` and `AnkaloopClient` also accept `stream_timeout` (max
gap between stream frames) and `prompt_timeout` (total wait for non-streaming prompts). Both
accept seconds, an `httpx.Timeout`, or `None`; prompt timeouts raise `StreamTimeoutError`
(a `PromptError` subclass).

If the prompt is a slash command, the stream emits `start`, the interaction event frames, and
then `complete`.

#### GET `/sessions/{session_id}/turns/{turn_id}`

Return the state and terminal result of a runtime-retained turn.

**Response** `200 OK`:
```json
{
  "session_id": "a1b2c3d4",
  "turn_id": "turn-123",
  "status": "completed",
  "response": "Done.",
  "reasoning_content": null,
  "error": null,
  "error_envelope": null
}
```

When the turn failed or was cancelled, `error` is a string and `error_envelope` holds
`{code, message, retryable, details}`. Returns `404` with `SESSION_NOT_FOUND` or
`TURN_NOT_FOUND` when the session or turn is unknown.

#### POST `/sessions/{session_id}/steer`

Add an instruction to the active turn's next LLM request without starting a new turn.

**Request Body**:
```json
{
  "content": "Use pytest instead of unittest",
  "images": [{"data": "<base64-encoded PNG>", "mime_type": "image/png"}]
}
```

`images` is optional and uses the same format as `/prompt`; content may be empty when
images are supplied.

**Response** `200 OK`:
```json
{
  "session_id": "a1b2c3d4",
  "accepted": true
}
```

`accepted` is `false` when no turn is active. Empty content returns `400` with `EMPTY_STEER`;
an unknown session returns `404` with `SESSION_NOT_FOUND`.

#### Image input

Prompts and steers may carry inline images. They are stored with the message as canonical
content blocks (`{"type": "image", "data": "<base64>", "mime_type": "image/png"}`) and sent to
the model as provider-native image parts (OpenAI `image_url` / Responses `input_image` /
Anthropic base64 image blocks). `mime_type` is optional when sending an image: it is inferred
from the image bytes, while an explicit value must match them. Images stay in the session
history, so switching to a vision model later still sends them.

Whether images are actually sent is decided per request from the model's declared capability:

1. an explicit `supports_images` in `[chat.model_config]` (or a provider profile's
   `model_config`) wins;
2. otherwise the models.dev database's input modalities (`image` present);
3. unknown models default to **text-only**.

A text-only target does not receive the image: the request replaces it with
`(image omitted: model does not support images)` (or `(tool image omitted: ...)` for tool
results), so the provider never rejects the request with a 400 that would poison later turns.

`read_file` also returns images: reading a PNG/JPEG/GIF/WebP file attaches it to the tool result
with its path and MIME type (up to 8 MB). For OpenAI-compatible chat completions the image is
delivered in a user message right after the tool results; Anthropic receives it inside the
tool result.

#### POST `/sessions/{session_id}/cancel`

Cancel the current operation in a session.

**Request Body** (optional):
```json
{
  "force": false
}
```

Set `force` to `true` to also clear queued prompts.

**Response** `200 OK`:
```json
{
  "status": "cancelled",
  "session_id": "a1b2c3d4"
}
```

#### GET `/sessions/{session_id}/history`

Get conversation history for a session.

**Query Parameters**:
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `limit` | integer | 50 | Number of most recent messages to return (1–200) |

**Response** `200 OK`:
```json
{
  "session_id": "a1b2c3d4",
  "messages": [],
  "total": 0,
  "returned": 0
}
```

#### DELETE `/sessions/{session_id}/history`

Clear conversation history for a session.

**Response** `200 OK`:
```json
{
  "status": "cleared",
  "session_id": "a1b2c3d4"
}
```

#### GET `/sessions/{session_id}/timeline`

Get recent durable, metadata-only execution events for a session.

**Query Parameters**:
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `limit` | integer | 100 | Maximum number of events (1–1000) |

**Response** `200 OK`:
```json
{
  "session_id": "a1b2c3d4",
  "events": [],
  "returned": 0
}
```

---

### Tools

#### GET `/tools`

List all available tools (built-in and MCP).

**Response** `200 OK`:
```json
{
  "tools": [
    {
      "name": "read_file",
      "description": "Read a text file from the local workspace...",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {"type": "string", "description": "Path to file"}
        },
        "required": ["path"]
      },
      "source": "builtin"
    },
    {
      "name": "mcp__filesystem__read_file",
      "description": "Read file via MCP",
      "parameters": {},
      "source": "mcp"
    }
  ],
  "total": 2
}
```

`source` is `builtin` or `mcp`.

#### GET `/tools/categories`

List tools grouped by category (`file`, `code`, `shell`, `web`, `mcp`, `other`).

**Response** `200 OK`:
```json
{
  "categories": {
    "file": ["read_file", "write_file", "apply_patch"],
    "code": ["grep"],
    "shell": ["bash"],
    "web": ["web_search", "web_fetch"],
    "mcp": [],
    "other": ["think", "todo", "memory"]
  },
  "total": 10
}
```

#### GET `/tools/{tool_name}`

Get details for a specific tool (same `ToolInfo` shape as an entry in `/tools`).
Returns `404` with `TOOL_NOT_FOUND` when the tool does not exist.

---

### Agents

#### GET `/agents`

List available agents.

**Response** `200 OK`:
```json
{
  "agents": [
    {
      "name": "coder",
      "description": "Main coding agent with full capabilities",
      "mode": "primary",
      "tools_count": 0
    },
    {
      "name": "explorer",
      "description": "Fast codebase exploration agent (read-only)",
      "mode": "subagent",
      "tools_count": 4
    }
  ],
  "total": 2
}
```

Built-in agents are `coder` (primary) and the subagents `explorer`, `planner`, and
`focused_coder`. Custom agents from the agent registry are included as well. A `tools_count`
of `0` means the agent does not restrict its tool list (for example the primary `coder` agent).

#### GET `/agents/{agent_name}`

Get details for a specific agent.

**Response** `200 OK`:
```json
{
  "name": "explorer",
  "description": "Fast codebase exploration agent (read-only)",
  "mode": "subagent",
  "max_steps": 100,
  "system_prompt_preview": "You are AnkaLoop Explorer...",
  "tools": ["read_file", "grep", "glob", "think"],
  "excluded_tools": ["write_file", "apply_patch", "bash"],
  "can_delegate": false
}
```

#### GET `/agents/{agent_name}/spec`

Get the full agent specification, including the complete `system_prompt`.

**Response** `200 OK`:
```json
{
  "name": "explorer",
  "mode": "subagent",
  "description": "Fast codebase exploration agent (read-only)",
  "max_steps": 100,
  "system_prompt": "You are AnkaLoop Explorer...",
  "tools": ["read_file", "grep", "glob", "think"],
  "excluded_tools": ["write_file", "apply_patch", "bash"],
  "can_delegate": false
}
```

Unknown agents return `404` with `AGENT_NOT_FOUND`.

---

### Events (SSE)

#### GET `/events`

Global Server-Sent Events stream (`text/event-stream`).

#### GET `/sessions/{session_id}/events`

Session-specific Server-Sent Events stream with the same event format, filtered to one
session. If the session does not exist, the stream emits a single `error` event:

```
event: error
data: {"type":"error","error":"Session not found: missing","code":"SESSION_NOT_FOUND"}
```

#### Event format

On connect, the stream sends a `connected` event:

```
event: connected
data: {"type":"connected","session_id":null,"timestamp":"2026-01-08T12:00:00.000000","payload":{}}
```

Subsequent events use the event type as the SSE event name and a `ServerEvent` JSON object as
the data:

```
event: session.status_changed
data: {"type":"session.status_changed","session_id":"a1b2c3d4","timestamp":"...","payload":{"status":"busy","turn_id":"turn-123"}}

event: tool.call_start
data: {"type":"tool.call_start","session_id":"a1b2c3d4","timestamp":"...","payload":{"tool_name":"read_file","arguments":{...}}}
```

If no event arrives for 30 seconds, the server sends a heartbeat:

```
event: heartbeat
data: {"type":"heartbeat","timestamp":"..."}
```

Event types currently emitted by the server include:

| Event Type | Description |
|------------|-------------|
| `session.status_changed` | Session status changed; also used for create/delete/error transitions (`status` is `created`, `deleted`, `error`, or a session status) |
| `prompt.received` | Prompt received (includes a truncated `content_preview` for multi-client sync) |
| `prompt.started` | Prompt processing started |
| `prompt.queued` | Prompt queued because the session was busy |
| `prompt.rejected` | Prompt rejected by conflict handling |
| `tool.call_start` | Tool execution started (`tool_name`, `arguments`) |
| `tool.call_complete` | Tool execution completed (`tool_name`, `success`, `duration_ms`) |
| `tool.call_error` | Tool execution failed (`tool_name`, `success`, `duration_ms`) |
| `message.chunk` | Assistant text chunk (`content`) |
| `agent.thinking` | Model reasoning trace (`content`) |

SSE is a notification channel; it does not carry the complete turn output. Use
`POST /sessions/{id}/prompt/stream` or the WebSocket API for streaming prompt responses.

---

## WebSocket API

### Connection

```
ws://localhost:8080/ws?session_id={session_id}
```

`session_id` is optional and pre-binds the connection to a session for event delivery. When
authentication is enabled, the handshake must include `Authorization: Bearer <key>` or
`X-API-Key: <key>`; otherwise the server closes with code `1008`.

On connect, the server sends an event frame:

```json
{
  "type": "event",
  "timestamp": "2026-01-08T12:00:00.000000",
  "payload": {
    "kind": "connected",
    "session_id": "a1b2c3d4"
  }
}
```

### Message Envelope

All WebSocket messages follow this structure:

```typescript
interface WSMessage {
  type: "request" | "response" | "event" | "error";
  id?: string;           // Request ID for correlation
  timestamp?: string;    // ISO 8601 timestamp added by the server
  payload: object;       // Message-specific payload
}
```

### Client → Server Requests

```json
{
  "type": "request",
  "id": "msg-123",
  "payload": {
    "action": "prompt",
    "session_id": "a1b2c3d4",
    "content": "Help me refactor this code",
    "priority": "normal",
    "images": [{"data": "<base64-encoded PNG>", "mime_type": "image/png"}]
  }
}
```

Supported `payload.action` values:

| Action | Payload fields | Response |
|--------|----------------|----------|
| `prompt` | `session_id` (required), `content`, `priority`, `images` (optional) | Streaming `response` frames for the turn |
| `cancel` | `session_id` (required), `force` (optional) | `response` with payload `{"action": "cancelled", "session_id": ...}` |
| `subscribe` | `session_id` (required) | `response` with payload `{"action": "subscribed", "session_id": ...}` |
| `ping` | — | `response` with payload `{"action": "pong"}` |

### Server → Client Responses

For a `prompt` request, each response frame wraps the same transport-neutral turn frames used
by `/prompt/stream` (note the inner `type` lives in `payload`):

```json
{
  "type": "response",
  "id": "msg-123",
  "timestamp": "2026-01-08T12:00:02.000000",
  "payload": {
    "type": "chunk",
    "turn_id": "turn-123",
    "content": "I'll help you refactor..."
  }
}
```

```json
{
  "type": "response",
  "id": "msg-123",
  "timestamp": "2026-01-08T12:00:03.000000",
  "payload": {
    "type": "tool",
    "turn_id": "turn-123",
    "event": "call_start",
    "tool_name": "read_file",
    "tool_id": "call_abc123",
    "arguments": {"path": "/src/main.py"}
  }
}
```

```json
{
  "type": "response",
  "id": "msg-123",
  "timestamp": "2026-01-08T12:00:10.000000",
  "payload": {
    "type": "complete",
    "turn_id": "turn-123",
    "status": "completed"
  }
}
```

Inner frame types are `start`, `reasoning`, `chunk`, `tool`, `stream.dropped`, `ping`,
`error`, and `complete`. Slash commands produce `start`, interaction event frames, and
`complete`.

### Server → Client Errors

Protocol and request errors use an error frame:

```json
{
  "type": "error",
  "id": "msg-123",
  "timestamp": "2026-01-08T12:00:05.000000",
  "payload": {
    "error": "Session not found: invalid-id",
    "code": "SESSION_NOT_FOUND"
  }
}
```

Error codes include `SESSION_NOT_FOUND`, `MISSING_SESSION_ID`, `UNKNOWN_ACTION`, and
turn-level codes such as `TURN_CANCELLED` or `AGENT_ERROR` (with `retryable` and `details`).

### Server → Client Events

Unsolicited events pushed to subscribers (session status, tool events, prompt lifecycle,
message chunks, agent thinking) use an `event` frame. In event frames the event name is in
`payload.kind`:

```json
{
  "type": "event",
  "timestamp": "2026-01-08T12:00:06.000000",
  "payload": {
    "kind": "session.status_changed",
    "session_id": "a1b2c3d4",
    "status": "busy",
    "turn_id": "turn-123"
  }
}
```

Connections have a bounded outbound queue; a client that falls too far behind is closed with
code `1013` (slow consumer).

---

## Error Handling

### HTTP Errors

Route-level errors raised by the server are returned by FastAPI under `detail`:

```json
{
  "detail": {
    "error": "Human-readable error message",
    "code": "ERROR_CODE"
  }
}
```

Authentication failures come from the auth middleware and are not wrapped:

```json
{
  "error": "Invalid or missing API key",
  "code": "UNAUTHORIZED"
}
```

Provider failures return a top-level error object with retry metadata:

```json
{
  "error": "Rate limit exceeded",
  "code": "PROVIDER_RATE_LIMIT",
  "retryable": true,
  "upstream_status": 429
}
```

| Provider error kind | HTTP status | Code |
|---------------------|-------------|------|
| `context_overflow` | 400 | `PROVIDER_CONTEXT_OVERFLOW` |
| `rate_limit` | 503 | `PROVIDER_RATE_LIMIT` |
| `timeout` | 504 | `PROVIDER_TIMEOUT` |
| Any other kind (`auth`, `connection`, `server`, `invalid_request`, `protocol`, `incomplete_stream`, `unknown`) | 502 | `PROVIDER_<KIND>` |

Uncaught server exceptions return `500`:

```json
{
  "error": "Internal error message",
  "code": "INTERNAL_ERROR",
  "details": null
}
```

### Error Codes

| Code | HTTP Status | Description |
|------|-------------|-------------|
| `EMPTY_STEER` | 400 | Empty steer instruction |
| `UNAUTHORIZED` | 401 | Authentication required or invalid API key |
| `SESSION_NOT_FOUND` | 404 | Session not found |
| `TURN_NOT_FOUND` | 404 | Turn not found |
| `TOOL_NOT_FOUND` | 404 | Tool not found |
| `AGENT_NOT_FOUND` | 404 | Agent not found |
| `SESSION_ALREADY_EXISTS` | 409 | Requested session ID already exists |
| `SESSION_BUSY` | 409 | Session is busy and `conflict_strategy` is `reject` |
| `MAX_SESSIONS_REACHED` | 429 | Server reached `max_sessions` |
| `INTERNAL_ERROR` | 500 | Unhandled server error |
| `PROVIDER_*` | 400/502/503/504 | Model provider failure (see table above) |
| `TURN_CANCELLED` | stream/WS frame | Turn was cancelled |
| `AGENT_ERROR` | stream/WS frame | Turn failed without a provider kind |

Streaming and WebSocket turn errors also carry `retryable` and `details`.

---

## SDK Usage

### Python SDK

```python
from ankaloop.client import AnkaloopClient

async with AnkaloopClient("http://localhost:8080", api_key=None) as client:
    # Create a session
    session = await client.create_session(cwd="/my/project")

    # Stream response chunks
    async for chunk in session.prompt_stream("Help me refactor"):
        print(chunk.content, end="")

    # Or wait for the full response
    response = await session.prompt_full("What did you do?")
    print(response)
```

Pass `api_key="..."` when the server requires authentication. Use `HTTPClient.steer(session_id,
content)` to send a steer instruction; it returns the same acceptance boolean as the API.
Streaming chunks are `ResponseChunk` objects with `content`, `chunk_type` (`text`, `reasoning`,
`tool_call`, `tool_result`, `error`, `complete`), `done`, and `metadata`.

### TypeScript/JavaScript

Generate TypeScript types from the server's OpenAPI schema with:

```bash
# Server must be running; uses npx openapi-typescript and falls back to manual generation
python scripts/generate_types.py --server http://localhost:8080 --output types/ankaloop-api.d.ts

# Force offline manual generation (no npx required)
python scripts/generate_types.py --manual --server http://localhost:8080 --output types/ankaloop-api.d.ts
```

Then use them with `fetch`:

```typescript
import type { paths } from './types/ankaloop-api';

const response = await fetch('http://localhost:8080/api/v1/sessions', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ cwd: '/my/project' })
});

const session = await response.json();
```

### WebSocket (JavaScript)

```javascript
const ws = new WebSocket('ws://localhost:8080/ws?session_id=my-session');

ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  if (msg.type === 'response' && msg.payload.type === 'chunk') {
    console.log(msg.payload.content);
  } else if (msg.type === 'event') {
    console.log(msg.payload.kind, msg.payload);
  }
};

ws.send(JSON.stringify({
  type: 'request',
  id: 'msg-1',
  payload: {
    action: 'prompt',
    session_id: 'my-session',
    content: 'Hello!'
  }
}));
```

---

## Rate Limiting and CORS

**Rate limiting**: The server does not implement rate limiting. Run it behind a reverse proxy
or only on a trusted network; authentication is enforced by the server API key when enabled.

**CORS**: Cross-Origin Resource Sharing is enabled by default for local development:

```toml
[server.cors]
enabled = true
allow_origins = ["http://localhost:*", "http://127.0.0.1:*", "tauri://localhost"]
allow_methods = ["*"]
allow_headers = ["*"]
allow_credentials = true
```

To customize, edit `~/.config/ankaloop/config.toml`.
