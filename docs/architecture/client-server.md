# Client/Server Architecture

AnkaLoop runs the same agent runtime behind several surfaces: the interactive CLI, an
HTTP/WebSocket server that remote clients can attach to, and an ACP adapter for editor clients.
This document describes how those pieces fit together. The wire-level HTTP, WebSocket, and SSE
contract is documented in the [API reference](../api/README.md).

```diagram
┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐
│  CLI (anka)      │   │  Python SDK      │   │  Editor (ACP)    │
│  interactive /   │   │  AnkaloopClient  │   │  Zed, T3 Code,   │
│  anka attach     │   │  HTTP / WebSocket│   │  etc.            │
└────────┬─────────┘   └────────┬─────────┘   └────────┬─────────┘
         │                      │                      │ stdio JSON-RPC
         │  CLI or HTTP/WS      │  HTTP/WS             │
         ▼                      ▼                      ▼
┌────────────────────────────────────────┐   ┌──────────────────┐
│  AnkaLoop Server (FastAPI)             │   │  ACP server      │
│  routes ─▶ SessionManager ─▶ Runtime   │   │  (acp/server.py) │
│  SSE events ◀─ EventBridge             │   │  thin adapter    │
│  WebSocket /ws                         │   └────────┬─────────┘
└────────────────────────────────────────┘            │
                                                      ▼
                                       ┌──────────────────────────┐
                                       │  EmbeddedClient          │
                                       │  Agent / Application     │
                                       │  Services                │
                                       └──────────────────────────┘
```

## Core runtime

The agent runtime is transport-neutral. `src/ankaloop/agent.py` owns the `Agent` class and tool
loop; `src/ankaloop/runtime.py` defines runtime-owned turns (`TurnHandle`, `TurnEventQueue`,
`TurnStatus`, and `ErrorEnvelope`); `src/ankaloop/application_services.py` wires shared
services (configuration, skills, memory, MCP, session store) for a process.

A prompt submitted to an agent creates a turn owned by the runtime, not by the transport that
submitted it. Streaming transports subscribe to that turn's event queue. When an HTTP stream
disconnects, the client stops receiving frames but the turn keeps running; its result remains
available through the turn status endpoint until the session is closed.

Turns expose three controls:

- **Queue**: a new prompt submitted while the session is busy is queued and runs after the
  current turn (or rejected with `conflict_strategy=reject`).
- **Cancel**: cancels the active turn, optionally clearing queued work.
- **Steer**: adds an instruction to the active turn's next LLM request without starting a new
  turn.

## HTTP/WebSocket server

The server is a FastAPI application created in `src/ankaloop/server/app.py` and started with
`anka serve`. It binds to `127.0.0.1:8080` by default and mounts the API under `/api/v1`:

- `health` routes (also available at the root: `/health`, `/info`, `/status`, `/connections`)
- `sessions` routes (create/list/get/delete, prompt, prompt stream, turn status, steer,
  cancel, history, timeline)
- `tools` and `agents` inspection routes
- SSE event streams (`/api/v1/events` and `/api/v1/sessions/{session_id}/events`)
- WebSocket endpoint at `/ws`

`SessionManager` (`src/ankaloop/server/session_manager.py`) creates `ManagedSession` objects,
each wrapping an `Agent`. `submit_prompt` hands prompts to the runtime and returns a
`TurnHandle`. The prompt stream uses shared frames from `src/ankaloop/server/turn_stream.py`
(`start`, `chunk`, `reasoning`, `tool`, `stream.dropped`, `ping`, `complete`, `error`), with
delta coalescing and keepalive pings; WebSocket prompt responses wrap the same frames.

The `EventBridge` (`src/ankaloop/server/event_bridge.py`) forwards runtime and session events
to both SSE subscribers and WebSocket `event` frames for clients that only need
notifications (session status changes, prompt lifecycle, tool call starts/completions).
Turn output itself is delivered on the prompt stream, not on the SSE channel.

### Authentication and security

Server authentication is configured in `[server.auth]` (`enabled` plus `api_key`) or with
`anka serve --api-key` / `ANKA_API_KEY`. When enabled, every `/api/v1/` route except
`/api/v1/health` requires `Authorization: Bearer <key>` or `X-API-Key: <key>`, and the
WebSocket handshake requires the same header. Binding to a non-loopback host without
authentication enabled is refused at startup (`ServerConfig.validate_security`).

The server does not terminate TLS and has no built-in rate limiting; deploy it behind a TLS
reverse proxy when exposing it beyond loopback.

### Server configuration

`[server]` in `~/.config/ankaloop/config.toml` controls `host`, `port`, `auth`, `cors`,
`session_timeout_minutes`, `max_sessions`, `work_dir`, and `default_agent`. CORS is enabled
by default for localhost and Tauri origins.

## Client SDK

`src/ankaloop/client/` provides one interface for all client modes:

- `AnkaloopClient(url, api_key=...)` — remote mode over HTTP, returning `ClientSession`
  objects with `prompt`, `prompt_stream`, `prompt_full`, and `cancel`.
- `AnkaloopClient.embedded()` — runs agents in-process without a server.
- `HTTPClient` — async HTTP client for the REST API, including `steer(session_id, content)`.
- `WebSocketClient` — streaming client for `/ws`.
- `EmbeddedClient` — local agent sessions (used by the ACP adapter and embedded mode).

`ResponseChunk` items yielded by streaming prompts carry `content`, `chunk_type` (`text`,
`reasoning`, `tool_call`, `tool_result`, `error`, `complete`), `done`, and metadata.
`stream_timeout` and `prompt_timeout` bound frame gaps and total waits respectively.

The CLI's `anka attach <url>` command is a thin HTTP client over the same API, with optional
`--api-key` authentication and session selection.

## ACP adapter

`src/ankaloop/acp/server.py` implements the Agent Client Protocol over stdio (`anka acp serve`,
optional `acp` extra). It is a translation layer over `EmbeddedClient`: each ACP session maps
to one AnkaLoop session, runtime turn events become `session/update` notifications, and
`session/load` replays stored conversation history. It keeps no conversation state of its own
and is independent of the HTTP server.

## Code layout

```text
src/ankaloop/
├── agent.py              # Agent orchestration and tool loop
├── runtime.py            # Turn handles, events, error envelopes
├── application_services.py
├── client/
│   ├── __init__.py       # AnkaloopClient
│   ├── base.py           # BaseClient, ResponseChunk, ClientMode
│   ├── embedded.py       # In-process sessions
│   ├── http_client.py    # REST + NDJSON streaming
│   ├── ws_client.py      # WebSocket client
│   └── session.py        # ClientSession wrapper
├── server/
│   ├── app.py            # FastAPI app, auth middleware, exception handlers
│   ├── config.py         # Server, auth, and CORS config
│   ├── routes/           # health, sessions, tools, agents
│   ├── session_manager.py
│   ├── turn_stream.py    # Shared streaming frames
│   ├── events.py         # SSE streams
│   ├── event_bridge.py   # Runtime/session events to SSE and WebSocket
│   └── websocket.py      # /ws connection manager and handlers
└── acp/
    └── server.py         # ACP stdio adapter
```

See the [API reference](../api/README.md) for request/response schemas, frame types, error
formats, and client examples.
