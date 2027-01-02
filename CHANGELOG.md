# Changelog

All notable changes to AnkaLoop are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Image input for prompts, steering and tool results**: prompts (`/prompt`, `/prompt/stream`,
  `/steer`, WebSocket and the HTTP/embedded clients) accept an optional `images` list of inline
  base64 images (`png`/`jpeg`/`gif`/`webp`, up to 8 MB each). `mime_type` may be omitted and is
  then inferred from the image bytes. Images become canonical content
  blocks in the session history and are converted per provider (OpenAI `image_url`, Responses
  `input_image`, Anthropic base64 image blocks). Image support follows the model capability gate:
  `[chat.model_config] supports_images` wins, then models.dev input modalities, otherwise the
  model defaults to text-only and receives the placeholder `(image omitted: model does not support
  images)` instead of a provider error. `read_file` now reads image files as image blocks too.

## [0.21.0] — 2027-01-01

### Added

- **`apply_patch` shows the changed lines** ([#143](https://github.com/tao12345666333/ankaloop/pull/143)):
  an update result now prints a capped unified diff of the updated file (`changes[].diff`), so the
  model can see what its patch did instead of re-reading the file.

- **MCP server directory and on-demand tool discovery**
  ([#136](https://github.com/tao12345666333/ankaloop/pull/136)): the system prompt now includes a stable
  list of configured MCP servers (with an optional per-server `description`), and the built-in
  `search_mcp_tools` tool lets the model search or list MCP tools and activate the matches within
  the same turn. Activated tools stay pinned for later turns and respect `tool_tiers`; per-server
  wildcard keys such as `"mcp__context__*": "always"` or `"hidden"` are now supported.
- **Agent Client Protocol (ACP) server** ([#135](https://github.com/tao12345666333/ankaloop/pull/135)):
  `anka acp serve` exposes AnkaLoop to ACP clients
  such as Zed and T3 Code over stdio (install with `pip install "ankaloop[acp]"`). Each ACP
  session maps to an embedded session, so model, tools, skills, and stored history are the ones
  AnkaLoop already uses. Prompts stream text, reasoning, tool calls, and context usage as
  `session/update` events; `session/load` replays the stored conversation; `session/list` shows
  sessions with a stored transcript; `session/cancel` stops the running turn and answers
  `stopReason: "cancelled"`; `session/close` releases a session's live resources while keeping
  its stored history.

### Fixed

- **A forced final answer reports the tool limit** ([#144](https://github.com/tao12345666333/ankaloop/pull/144)):
  when a per-request tool limit (`bash` per request, `read_file` per conversation/session, MCP per
  tool) was hit, the loop replaced the remaining tool calls and forced a final answer without
  emitting any event, so the turn looked like a normal completion. It now emits `tool.call_limited`
  with the limited tool names and the step.
- **`bash` keeps background jobs and both ends of long output**
  ([#142](https://github.com/tao12345666333/ankaloop/pull/142)): command output now goes to a log
  file instead of a pipe, so a call no longer blocks until its timeout when a background job holds
  the descriptor, and the job survives the call. On timeout SIGINT goes to the process group and
  only what is left of the foreground is SIGKILLed, so servers started with `cmd &` keep running;
  the timeout result keeps the output produced so far and says what happened. Long output keeps
  1/3 head and 2/3 tail on line boundaries, the dropped middle is described by character and line
  counts, the full log is saved to a file named in the marker (`grep -n` / `sed -n` hints), and
  `\r` redraws collapse to their last frame.
- **A failing tool call keeps its output** ([#141](https://github.com/tao12345666333/ankaloop/pull/141)):
  a failed `ToolResult` was rendered to the model as `Error: {error}` only, so a non-zero `bash`
  exit arrived as `Error: Command exited with code 1` with no stdout/stderr — a failing test run
  or compiler error was invisible. `ToolResult.model_text()` now returns the output followed by
  the error (and reports an error that repeats the content only once); the tool loop and memory
  review both use it.
- **MCP tools can be triggered by naming their server**: progressive tool selection only treated
  the exact `mcp__<server>__<tool>` alias as an explicit mention, and `mcp__*` tools default to
  `on_demand`, so natural messages such as "用 context 搜索…" or "use context search…" never
  exposed the configured server's tools and could not add them once the prompt prefix was frozen.
  A standalone mention of an MCP server name now counts as an explicit mention for that server's
  tools, including after the tool list is frozen; naming a full tool alias still selects only that
  tool.
- **HTTP server configuration and tool metadata**: `GET /api/v1/tools/categories` is no longer
  shadowed by the `/{tool_name}` route, `GET /api/v1/tools` now includes the same parameter schemas
  and MCP source metadata as the detail endpoint, and `anka serve` forwards `[server]` host, port,
  work directory, CORS, session timeout, max sessions, and default agent settings while explicit
  CLI flags still override them. CORS wildcard origins such as `http://localhost:*` now match
  preflight requests.
- **`read_file` and session limits honored**: `[chat] default_max_lines` and `[chat] read_roots`
  now constrain `read_file`, and idle server sessions expire according to
  `[server] session_timeout_minutes`.
- **`llm.usage` reaches turn stream subscribers**: per-model-call token usage and context
  occupancy were only delivered to event callbacks and the timeline. They are now published on
  the turn stream too, so transports that relay a turn's events can report usage.

### Removed

- Removed the unused `ankaloop.protocol` adapter package
  ([#140](https://github.com/tao12345666333/ankaloop/pull/140)), the deprecated `message_queue`
  compatibility layer, unused project-rules/event-bridge/patch helpers, the unused `sse-starlette`
  dependency, and a duplicated tool-call pairing repair implementation.

## [0.20.0] — 2026-12-27

### Added

- Add thread-safe steering of active turns at LLM request boundaries, including durable user-message
  history and ordered delivery of multiple instructions. Instructions accepted after a turn's last
  LLM request start a follow-up turn instead of being dropped, and failed or cancelled turns report
  undelivered instructions with a `message.steer_undelivered` event. The HTTP server exposes
  `POST /api/v1/sessions/{session_id}/steer` and `HTTPClient.steer()` for remote integrations.

## [0.19.0] — 2026-12-23

### Added

- **Gateway-aware context window discovery, reactive overflow self-healing, and cache-preserving
  compaction** ([#121](https://github.com/tao12345666333/ankaloop/pull/121)):
  - **Gateway `/models` discovery & model ID normalization**: Custom OpenAI-compatible gateways are
    probed once per base URL (`GET /models`, cached with negative caching on failure) to read
    declared `context_window`/`context_length`/`max_output_tokens`, while `models_db` strips
    multi-segment gateway routing prefixes, cloud prefixes (`us.anthropic.*`), and variant/date
    suffixes (`:thinking`, `@20250514`, `-v1:0`) with version-boundary and non-chat guards.
  - **Authoritative resolution, runtime calibration & removal of hardcoded model tables**: Context
    window resolution tracks its source (`config > calibrated > gateway > database > default`) and
    removes the hardcoded `MODEL_CONTEXT_WINDOWS` table and string-based family heuristics. Unknown
    models fall back to the soft `DEFAULT_CONTEXT_WINDOW` without being blocked by local preflight
    checks, auto-selected `max_tokens` is clamped to remaining headroom, and provider overflow
    errors automatically calibrate the runtime window.
  - **Provider overflow detection & single-attempt recovery**: `classify_provider_error` recognizes
    overflow errors across major providers/gateways (including HTTP 413 and silent overflows,
    excluding TPM/rate-limit errors). Both `TurnService` and `ToolLoop` recover with at most one
    compact-and-retry attempt.
  - **Usage-anchored incremental compaction & CJK accuracy**: Auto-compaction anchors on API
    `usage` with configurable `[context]` `compact_reserve_tokens`, `compact_keep_recent_tokens`,
    and optional `auto_compact_threshold_tokens`, uses CJK-aware fallback token estimation,
    updates prior summaries incrementally via `<previous_summary>` with `cache_retention="none"`,
    and rejects empty, truncated, or tool-calling summaries.
  - **Prompt cache prefix stability & telemetry**: `[context].freeze_prompt_prefix` (default `true`)
    keeps the system prompt byte-identical and freezes the alphabetically sorted tool list per
    compaction generation (appending newly matched skills to the user turn and avoiding in-place
    mutation of old tool outputs). `[chat].prompt_cache` (`"auto" | "off" | "short" | "long"`)
    adds Anthropic `cache_control` breakpoints and OpenAI `prompt_cache_key`, while session usage
    tracks `cache_hit_rate` and `total_cache_missed_tokens`.

- **Context.dev is a third built-in provider for `web_search` and `web_fetch`**
  ([#118](https://github.com/tao12345666333/ankaloop/pull/118)): Context.dev
  serves search and scrape without an account, so it joins Exa and Firecrawl as a keyless
  option. `auto` now tries Exa, then Firecrawl, then Context.dev, and only reports failure when
  all three fail instead of stopping at the second; `backend="context.dev"` pins it. Keyless
  search returns titles, URLs, and descriptions (its per-result Markdown needs an account), so
  `fetch_content=True` asks for Markdown only when `CONTEXT_DEV_API_KEY` is set, and a scrape
  always sends `sharedParams.mainContentOnly` (the top-level `mainContentOnly` alias is not a
  field at all: keyed requests reject it with `400 INPUT_VALIDATION_ERROR`, keyless with
  `401 KEYLESS_OPTION_REQUIRES_KEY`), so `only_main_content=False` is an explicit instruction
  instead of dependence on a server default. A refused request raises the provider's own
  message rather than a bare HTTP status, and an empty `markdown.data` behind
  `success: false` (for example a 404) is treated as an error so it cannot look like an empty
  page. A keyless `fetch_content=True` search now says the content was skipped rather than
  returning results that silently lack it. The endpoint is overridable with
  `ANKA_CONTEXT_DEV_API_URL` / `CONTEXT_DEV_API_URL`.
  Search-result and fetched-page rendering moved into `_render_search_results` /
  `_render_fetched_page` so all three providers share one format.

### Fixed

- **A pinned `backend="exa"` search with a domain filter no longer answers from the wrong
  provider**: Exa has no domain filtering, so that combination was documented to fall through to
  Firecrawl and always did, because the Firecrawl branch ran unconditionally. Gating it on
  `backend in {"auto", "firecrawl"}` quietly dropped that handoff and served the request from
  Context.dev instead, so a caller who explicitly asked for Exa got a third provider with no
  warning. The branch now also runs when `backend == "exa"` and a domain filter is set.
- **Fallback notes name the provider that failed, with the reason**: they read
  `primary web search provider failed` / `fallback web search provider failed`, which stopped
  meaning anything once a third provider existed — the second note no longer identified Firecrawl
  as opposed to Context.dev, and Firecrawl's exception was discarded while Context.dev's was kept.
  Both tools now record `<provider> web <search|fetch> provider failed: <exception>` and carry the
  same detail on a pinned-provider failure, which is also returned as the tool error.

## [0.18.8] — 2026-11-09

### Added

- **Interactive CLI reports its state to Herdr and other OSC 7501 terminals**
  ([#106](https://github.com/tao12345666333/ankaloop/pull/106)): `anka` now
  emits the terminal *Program Status Protocol* sequence (OSC 7501) as a turn starts
  (`working`), before every prompt (`idle`), on a failed turn (`error`), and on exit
  (`done` then `clear`), so the session shows up in Herdr's Agents panel with the correct
  state instead of looking like a plain shell. Reports go straight to `/dev/tty` and are a
  silent no-op where there is no terminal, so piped and captured output are unchanged. Set
  `ANKALOOP_PROGRAM_STATUS=0` (also `false`/`off`/`no`/`disabled`) to opt out.

  Reports follow revision 0.4 of the *Program Status Protocol*
  ([spec](https://control-codes.page/proposals/osc-7501/)), so any terminal that reads OSC 7501
  (Herdr, Ghostty, Rex, Solo, phux) understands them. `msg` is stripped of control characters
  before being base64-encoded: the spec rejects a report whose message decodes to a newline or
  a tab — which `str(exc)` routinely contains — and a strict terminal would then drop the
  whole report, losing the `error` state along with it. A report that would exceed the
  4,096-byte limit is sent without its message rather than being discarded by the terminal.

### Fixed

- **A slow consumer no longer loses a turn's event stream**
  ([#110](https://github.com/tao12345666333/ankaloop/pull/110)): each subscriber had a 256-frame
  queue fed without backpressure, and when it filled the relay dropped the subscriber and emitted
  an `error` frame with code `SLOW_CONSUMER`, so a consumer could not tell a dropped stream from
  a failed turn. Delta frames (`chunk`, `reasoning`) are now coalesced per turn and written at
  most once every ~16 ms, and buffered content is always flushed before a `tool` frame and
  before the terminal frame, so a model that emits one fragment per token cannot produce
  thousands of frames per second; the first fragment of a burst is still written immediately, so
  the change adds no latency to the start of a response. The queue is now budgeted in bytes
  instead of frames, so one large tool payload and a one-token delta no longer consume the same
  budget, and when the budget is exceeded only delta frames are discarded: `tool`, `error`, and
  `complete` frames are always delivered, and a `stream.dropped` frame carries the number of
  discarded delta frames so a consumer can log the gap instead of inferring one. Reasoning
  models, which emit one `message.reasoning` frame per token fragment, were the most likely to
  hit the old limit.

---

## [0.18.7] — 2026-11-01

### Changed

- **Offline context-window table refreshed and de-duplicated**
  ([#103](https://github.com/tao12345666333/ankaloop/pull/103)): the built-in fallback list was
  a snapshot of the 2025 model lineup (GPT-5.1/5.2 at 400K, Claude 4.5 at 200K, DeepSeek at
  64K, Qwen/GLM at 128K), so an offline run — or any model the models.dev cache did not know —
  sized compaction against windows that were several generations stale, and models were capped
  far below their real capacity. The table now pins the current generation of OpenAI (GPT-5.5+),
  Anthropic (Claude 5+), Google (Gemini 3.6+), DeepSeek (V4+), ZAI/GLM (5.2+), Moonshot (Kimi
  K3+) and MiniMax (M3+). Releases older than those floors and families without an entry (Grok,
  Mistral, Qwen) are left to the models.dev cache and the family heuristics instead of being
  frozen at a number here. Matching is case-insensitive and substring-based, so a group or
  provider prefix (`group/deepseek-v4-flash`) and a dated snapshot resolve, and an entry only
  answers a model with the same version segment, so a current-generation entry is never borrowed
  by an older release (`claude-opus-5` does not answer `claude-opus-4-5`).
- **Family heuristics raised to each family's median window on models.dev**
  ([#103](https://github.com/tao12345666333/ankaloop/pull/103)): Qwen and Mistral 128K → 262K,
  Grok 256K → 500K, GPT-6 added at 1.05M, so an unpinned model is no longer under-sized
  relative to what most of its family actually ships. Non-conversational variants (embeddings,
  TTS, image generation) now resolve to 8,192 instead of inheriting a 1M family window that the
  request-size preflight would then reject every request against.
- **`models_db.BUILTIN_MODELS` is now the same table as `compaction.MODEL_CONTEXT_WINDOWS`**
  ([#103](https://github.com/tao12345666333/ankaloop/pull/103)) instead of a hand-copied
  duplicate. The two had already drifted apart, so an offline lookup and the compaction
  threshold could disagree about the same model. `DEFAULT_CONTEXT_WINDOW` is likewise
  re-exported from its single definition.

### Fixed

- **LLM provider and models.dev requests identify as AnkaLoop**
  ([#104](https://github.com/tao12345666333/ankaloop/pull/104)): the provider SDK clients
  (any-llm → OpenAI/Anthropic SDKs) and the models.dev database fetch now send
  `AnkaLoop/<version>` instead of the libraries' defaults (`OpenAI/Python ...`,
  `anthropic-sdk-python/...`, `python-httpx/...`), so a deployment shows up as AnkaLoop in the
  provider's request logs instead of as an anonymous SDK. An explicit `extra_headers`
  User-Agent still overrides the default, and `ANKA_EXTRA_UA` appends a deployment marker, e.g.
  `AnkaLoop/0.18.7 prod-east`, for gateways that require per-deployment identification.

## [0.18.6] — 2026-10-30

### Fixed

- **Telegram bot restarts itself after transient startup failures**
  ([#100](https://github.com/tao12345666333/ankaloop/pull/100)): the background bot thread
  previously exited permanently on any startup error (e.g. a Telegram timeout while the host
  sandbox network was still coming up), leaving the bot unresponsive for the rest of the server's
  lifetime while only a bare "Telegram bot failed to start" line was logged. The thread is now a
  watchdog loop that retries indefinitely with capped exponential backoff (5s → 60s), releases the
  bot's global registrations (telegram_* tools, EventBus notification handlers) between attempts,
  logs full tracebacks, and does not respawn after a clean stop.

---

## [0.18.5] — 2026-10-26

### Fixed

- **Heartbeat replies [SILENT] when there are no tasks**
  ([#98](https://github.com/tao12345666333/ankaloop/pull/98)): the built-in `heartbeat` skill
  told the agent to answer `HEARTBEAT_OK` when `HEARTBEAT.md` was empty or had nothing
  actionable, but scheduled runs only suppress a notification for the `[SILENT]` marker, so
  every quiet 30-minute check was delivered to the user as noise. The skill now replies
  `[SILENT]`, which scheduled runs drop silently.

---

## [0.18.4] — 2026-10-25

### Fixed

- **User-level hooks resolve through the shared config directory**
  ([#97](https://github.com/tao12345666333/ankaloop/pull/97)): `HooksManager` reassembled the
  user config dir from `XDG_CONFIG_HOME` at load time instead of importing
  `constants.CONFIG_DIR` like memory, sessions, the event bus, skills, and the CLI. A process
  that rebinds the config dir the established way therefore kept loading `hooks.toml`,
  `hooks/*.md`, and `plugins/` from the default location, so its hooks appeared not to exist.
  Hooks and plugin hooks now follow the same binding as the rest of the runtime.
- **Memory dream no longer silently skips events**
  ([#94](https://github.com/tao12345666333/ankaloop/pull/94)):
  a consolidation pass fetched only the newest `DREAM_MAX_EVENTS` (80) events and persisted the
  window maximum as the `last_event_id` cursor, so any backlog that grew past one window between
  passes (long dream intervals, many concurrent sessions) was skipped forever. The dreamer now
  pages through every unconsolidated event oldest-first via the new
  `SQLiteMemoryStore.get_events_after` and consolidates them in batches of `DREAM_MAX_EVENTS` per
  LLM call, advancing the cursor only over consolidated batches — no event is dropped while each
  prompt stays bounded.
- **Memory dream stale-lock takeover no longer races**
  ([#94](https://github.com/tao12345666333/ankaloop/pull/94)):
  two dreamers could both conclude the same stale lock was theirs to take over (each read the
  stale timestamp, then unlinked the file, so the second unlink could delete the winner's freshly
  created lock) and run consolidation concurrently. Takeover is now atomic: the lock file is moved
  aside with a unique rename that only one process can win, the moved file's timestamp is
  re-checked before creating a replacement, a still-live lock is put back untouched, and release
  only removes the lock token the current acquisition wrote.

---

## [0.18.3] — 2026-10-24

### Changed

- Version-only release: 0.18.2 was published from a tag outside the standard PR-based
  release flow; 0.18.3 ships the same content through the normal PR process. No functional
  changes.

---

## [0.18.2] — 2026-10-24

### Fixed

- **Truncated LLM responses no longer reported as clean success** ([#90](https://github.com/tao12345666333/ankaloop/issues/90)):
  the tool loop now inspects the response `stop_reason` before accepting a final answer.
  When the provider cuts the answer off (`finish_reason="length"` and equivalents), the loop
  asks the model to continue (up to 3 continuations) and commits the concatenated text; if the
  answer is still incomplete, the returned text is visibly marked as truncated, a warning is
  printed and logged, and a `message.truncated` event is emitted. Streaming responses that end
  without any finish reason (dropped connection, proxy timeout, provider abort) now raise
  `IncompleteStreamError` — retried automatically when nothing was emitted yet, and surfaced as
  a structured provider failure (`PROVIDER_INCOMPLETE_STREAM`) once partial output reached the
  user — instead of silently committing partial text as the final message.
- **Unknown models no longer capped at 8192 output tokens** ([#91](https://github.com/tao12345666333/ankaloop/issues/91)):
  models missing from the model database (custom gateways, aliases, brand-new releases) now
  send no `max_tokens` at all instead of the silent `DEFAULT_OUTPUT_LIMIT` fallback, so the
  provider's own default applies. The Anthropic API requires `max_tokens`, so unknown models
  on Anthropic-protocol endpoints send an explicit `DEFAULT_OUTPUT_LIMIT` instead — raised
  from 8192 to 32768 to match the current model landscape (models.dev: ~80% of models allow
  ≥32K output) — rather than the smaller 8192 any-llm would backfill. A one-time warning per
  model points operators at the `[chat.model_config] output_limit` override, which continues
  to take precedence everywhere `max_tokens` is computed.
- **Telegram streaming shows a transient "thinking" indicator while the model reasons**
  ([#89](https://github.com/tao12345666333/ankaloop/pull/89)): the Telegram streaming delivery
  manager now consumes the `message.reasoning` channel added in 0.18.0. Reasoning text is shown
  as a transient status indicator while the turn runs and is replaced by the final response, so
  Telegram users see that the agent is working during long reasoning phases (e.g.
  Reflection/Beam models) instead of getting no feedback, and reasoning never lands in the
  delivered reply.

---

## [0.18.1] — 2026-10-19

### Fixed

- **Session conflict poisoning after process recreation** ([#86](https://github.com/tao12345666333/ankaloop/issues/86)):
  a serving process recreated underneath a long-lived session (supervisor restart, sandbox
  pause/resume, snapshot restore) no longer fails every later turn with `SessionConflictError`.
  Each turn now adopts the persisted state up front when the store revision differs from the
  process's in-memory revision, so the model sees the full store history, and the end-of-turn
  commit rebases its append-only turn delta onto the newest persisted state, with bounded
  retries on conflict, instead of discarding the completed turn. True divergence (e.g. the
  session was reset on disk) still surfaces the conflict, and stale owners still cannot reset
  a newer session.

---

## [0.18.0] — 2026-10-18

### Added

- **Model reasoning exposed as a separate channel** ([#82](https://github.com/tao12345666333/ankaloop/issues/82)):
  reasoning-capable models (e.g. DeepSeek reasoning, GPT-5, models emitting `<think>` tags) no
  longer have their reasoning folded into the answer stream by default. Streaming APIs emit
  dedicated `reasoning` frames (`message.reasoning` agent events, `ResponseChunk` with
  `chunk_type="reasoning"` in the Python clients, `agent.thinking` broadcasts on the server
  event bus), and terminal results carry a `reasoning_content` field on `TurnResult`,
  `PromptResponse`, and `GET /sessions/{id}/turns/{turn_id}`. `chunk` frames and `response`
  now contain answer content only, including for models that wrap reasoning in `<think>` tags,
  which are split out incrementally during streaming.
- **`[chat] reasoning_as_content` config knob**
  ([#82](https://github.com/tao12345666333/ankaloop/issues/82), default `false`): set to `true`
  to restore the legacy behavior of folding reasoning into message content with no separate
  reasoning channel.
- **`requires_reasoning_echo` config knob**
  ([#82](https://github.com/tao12345666333/ankaloop/issues/82), default `false`, settable
  top-level or per `[chat.providers.<name>]` profile): when enabled, every assistant message
  committed to the conversation history carries the `reasoning_content` it was returned with, so
  it is replayed to the provider on later turns. Providers that mandate the echo (rejecting
  multi-turn requests whose history assistant messages lack it) become usable; everywhere else
  the trace stays dropped so it never inflates prompt tokens. The final assistant message of a
  turn is now committed through the tool loop's message delta (same content and position as
  before) so the echo covers it too.

---

## [0.17.1] — 2026-10-17

### Added

- **Configurable prompt timeouts (`stream_timeout` / `prompt_timeout`)**
  ([#79](https://github.com/tao12345666333/ankaloop/issues/79)): `HTTPClient`,
  `WebSocketClient`, and the `AnkaloopClient` facade now accept a `stream_timeout` for streaming
  prompt requests, and `HTTPClient` and the facade also accept a `prompt_timeout` for
  non-streaming ones — each is seconds, an `httpx.Timeout` for fine-grained control (e.g. an
  unbounded `read` timeout with bounded `connect`/`write`), or `None` to wait indefinitely,
  replacing the hardcoded 300 seconds. `stream_timeout` bounds the gap between stream frames, so
  clients consuming turns with long-running tool calls can disable it without losing bounded
  connect/write timeouts; `prompt_timeout` bounds the entire wait until the turn completes.
- **Server keepalive frames on prompt streams**
  ([#79](https://github.com/tao12345666333/ankaloop/issues/79)): when a turn produces no events
  for `stream_keepalive_seconds` (new `ServerConfig` field, default 15s, `None` disables), the
  NDJSON and WebSocket prompt streams emit a `{"type": "ping"}` frame. Proxies and clients with
  read timeouts therefore no longer drop healthy streams while a long tool execution produces no
  output, and consumers can distinguish "turn working" from "connection dead". Clients
  dispatching on known frame types ignore `ping` frames, so this is backward compatible.

### Fixed

- **Prompt timeout error fidelity** ([#79](https://github.com/tao12345666333/ankaloop/issues/79)):
  prompt timeouts now raise `StreamTimeoutError` (a
  `PromptError` subclass with code `STREAM_TIMEOUT`) whose message names the underlying exception
  type, and generic prompt failures fall back to the exception class name when `str()` is empty —
  httpx timeout exceptions stringify to `""`, which previously produced an unhelpful
  `"Stream failed: "`. The turn keeps running server-side in either case.

---

## [0.17.0] — 2026-10-13

### Added

- **Remote memory backend (`[memory] backend = "http"`)**
  ([#75](https://github.com/tao12345666333/ankaloop/pull/75)): a new `[memory]` config
  section lets multiple AnkaLoop processes and environments share one long-term
  memory through a remote HTTP service instead of local files. When enabled,
  `get_memory_manager()` returns an `HttpMemoryManager` that maps every memory
  operation (context injection, long-term memory, history, facts, persona, stats)
  to one HTTP call, so the agent, the `memory` tool, sub-agents, and Telegram all
  use the remote transparently. Reads degrade to empty context when the remote is
  unreachable; failed writes are staged in a local outbox
  (`~/.config/ankaloop/memory-outbox.jsonl`) and replayed in order once it
  recovers. `token` (or the `ANKA_MEMORY_TOKEN` env var) configures a bearer
  token; `scope` semantics pass through unchanged. The API contract is documented
  in `docs/memory.md`.

### Fixed

- **Interactive CLI no longer reports "Event loop is closed" after a turn**
  ([#76](https://github.com/tao12345666333/ankaloop/pull/76)): the
  CLI runs each prompt in its own `asyncio.run` loop, and the per-turn LLM
  client was left for garbage collection without being closed. The provider
  SDK's HTTP client finalizer then scheduled transport cleanup on whatever loop
  happened to be running later, and closing connections bound to the earlier,
  already-closed loop failed with `RuntimeError: Event loop is closed`. LLM
  clients (`BaseLLMClient.aclose()`) are now closed deterministically on the
  loop that served them at every creation site: the main turn, compaction, and
  the pre-compaction memory flush.

- **XDG_CONFIG_HOME honored consistently**
  ([#76](https://github.com/tao12345666333/ankaloop/pull/76)): session stores, transcripts, model
  cache, prompt history, and log paths now honor `XDG_CONFIG_HOME` instead of
  hardcoding `~/.config`, matching the config directory resolution. The shared
  constant lives in `ankaloop.constants.CONFIG_DIR`.

---

## [0.16.0] — 2026-10-09

### Added

- **Dynamic provider credentials (`api_key_command` / `auth_header`)**: a provider
  profile (or top-level `[chat]`) can now declare `api_key_command` — a shell command
  such as `agent-auth-cli token --name kong` — that AnkaLoop executes lazily when the
  LLM client is created, caching the result and refreshing it before expiry (JWTs are
  cached until their `exp` claim minus a 60s margin, or `api_key_command_ttl_seconds`
  if set, whichever comes first; other tokens default to a 300s TTL). The command takes
  precedence over a static `api_key`, which is kept as a fallback when the command
  fails. A cached token that the provider rejects with a 401 is invalidated so the next
  client creation re-runs the command. The new `auth_header` option (e.g.
  `"Authorization: Bearer {api_key}"`) renders the resolved key into an explicit HTTP
  header for gateways that reject the provider SDK's default credential header.

- **Reasoning effort configuration**: a new `reasoning_effort` setting (in `[chat]`,
  per `[chat.providers.<name>]` profile, or via `ANKA_REASONING_EFFORT`) controls the
  reasoning/thinking effort for models that support it. Accepted values are `none`,
  `minimal`, `low`, `medium`, `high`, `xhigh`, and `max`; leaving it unset (or `auto`)
  keeps the provider default and sends nothing. The level is forwarded on every model
  request and mapped to each provider's dialect (`reasoning_effort` for chat
  completions, `reasoning: {"effort": ...}` for OpenRouter and the Responses API), and
  can still be overridden per call. Invalid values fail fast with a clear error when
  the client is created.

- **OpenTelemetry tracing**: a new `[tracing]` config section (and standard `OTEL_*`
  environment variables) emits one trace per conversation turn following the GenAI
  semantic conventions: `invoke_agent` → `chat` / `execute_tool` / `ankaloop.hook` /
  `ankaloop.prepare_context` / `ankaloop.compact_context`, with subagent turns nested
  under the delegating `execute_tool task` span. Spans carry token usage, context size,
  tool outcome, denial reason, and the existing runtime events; prompt/tool content is
  off by default and opt-in via `capture_content`. Inbound `traceparent` headers on the
  HTTP/WebSocket server are honoured, hook subprocesses receive `TRACEPARENT`, and
  `trace_id` is returned on the prompt response and every `turn.*` event. Only
  `opentelemetry-api` is a core dependency; install `ankaloop[tracing]` for the SDK and
  OTLP exporter. See `docs/tracing.md`.

### Changed

- **fastmcp upgraded to >=3.4.0,<4**: fastmcp 2.x imports `authlib.jose` at import
  time, which authlib 1.7+ deprecates in favor of `joserfc`, printing an
  `AuthlibDeprecationWarning` on every launch. fastmcp 3.4.0 migrated its auth stack
  to `joserfc` (PrefectHQ/fastmcp#4221), so the warning is gone and the dependency
  tree is ready for authlib 2.0. AnkaLoop only uses fastmcp's client API (`Client`,
  `StdioTransport`, `StreamableHttpTransport`), which is unchanged in 3.x; verified
  against live stdio and remote (Exa) MCP servers.

### Fixed

- **Non-streaming Anthropic requests no longer fail the SDK's client-side timeout
  guard**: the Anthropic SDK refuses non-streaming requests whose `max_tokens` could
  exceed its default 10-minute budget unless the caller supplies an explicit `timeout`,
  so unbounded-output requests failed before anything was sent. `AnyLLMClient` and
  `OpenAIResponsesClient` now forward the configured `request_timeout_seconds` (or a
  600s default) as the per-request `timeout` on non-streaming calls for providers with
  native timeout support; streaming calls are unchanged.
- **Requests now carry a bounded output-token limit**: `AnyLLMClient` and
  `OpenAIResponsesClient` never put `max_tokens`/`max_output_tokens` on the wire
  unless the caller passed one, so providers that preflight affordability against
  credit limits (e.g. OpenRouter) assumed worst-case output (131072 tokens for
  `z-ai/glm-5.3-flash`) and rejected requests with HTTP 402. When the caller omits a
  limit, the clients now send the configured `[chat.model_config] output_limit` (or
  the models.dev database value, default 8192); explicit
  `max_tokens`/`max_completion_tokens`/`max_output_tokens` still win.

- **Progressive tool selection works for Chinese input**: `_tokenize` only matched
  ASCII, so Chinese user input produced an empty token set — task classification fell
  back to `general`, keyword scores were always 0, and every `on_demand`/`frequent`
  tool (`apply_patch`, `todo`, `memory`, `task`, MCP tools) scored 0.0 and was
  excluded below the relevance threshold at the start of each session. The tokenizer
  now emits CJK character bigrams alongside ASCII words, `TASK_PATTERNS` and
  `TOOL_KEYWORDS` gained two-character Chinese synonyms, and keyword scoring compares
  ASCII and CJK vocabularies separately (taking the max) so English scores are
  unchanged. Two gaps remain by design: pure-Chinese input still cannot reach MCP
  tools or skills via keywords, because MCP tool descriptions and skill metadata are
  typically English — closing that needs bilingual metadata or embedding-based
  matching.
- **`ANKA_CHAT_MODEL` is honored again**: the VM and Docker deployment modes pass the
  chat model through this variable (systemd `EnvironmentFile` / container env) and expect
  AnkaLoop to read it, but the reader was removed together with the legacy REPL chat path,
  so both modes silently fell back to the default model. `create_llm_client` now resolves
  the model as config `chat.model` > env > default, matching the existing
  `ANKA_OPENAI_BASE` / `OPENAI_API_KEY` fallbacks. (GMI AgentBox and Kubernetes
  deployments were unaffected: `gmi-entrypoint.sh` writes the model into the generated
  `config.toml`.)

---

## [0.15.0] — 2026-09-19

### Changed

- **Tightened CI quality gates**: the lint job now installs the project
  (`pip install -e ".[dev,telegram]"`) so mypy type-checks against real dependencies and
  runs as a blocking check (the previous `continue-on-error` let type errors through), and
  ruff lint/format now cover `tests/` as well as `src/`, matching the Makefile. Coverage
  flags moved out of the default `pytest` addopts into CI and `make test-cov`, so plain
  local test runs no longer pay for coverage collection.
- **Consolidated deployment assets under `deploy/`**: the former `deploy-k8s/`,
  `deploy-vm/`, and `deploy-gmi/` directories now live at `deploy/k8s/`, `deploy/vm/`,
  and `deploy/gmi/`, and the root `Dockerfile` plus compose example moved to
  `deploy/docker/`. All deployment assets were renamed from the legacy `amcp` naming
  to `ankaloop` (systemd unit, paths, namespaces, and deploy-time environment
  variables), and the `docker` mode gained the same in-place self-restart
  supervisor already used by the `vm` and `k8s` modes (`/docker:restart`).
  Deployment examples now contain placeholders only; real values stay in
  gitignored local files.

### Fixed

- Removed the stale "(Agent Model Context Protocol)" expansion from `examples/README.md`,
  corrected the post-clone directory name (`cd ankaloop`) in `CONTRIBUTING.md`, and updated
  the bug report template to ask for the AnkaLoop version instead of "AMCP Version".

---

## [0.14.0] — 2026-08-29

Stable release of the AnkaLoop rename line introduced in 0.14.0-rc.1.

### Added

- **Durable tool-boundary journal** (`#50`): persistent intent and outcome events expose
  interrupted tool calls after a crash without automatically retrying operations that may have
  side effects. A `/recovery` command reports unsettled operations for the current Telegram
  session, acknowledges them durably on demand (idempotently, keeping the evidence), and scans
  orphaned journals read-only; acknowledgement is fail-closed while a turn is still active, and
  unreadable journals are reported as requiring attention instead of being silently skipped.
- **Provider extra headers with OpenRouter attribution** (`#45`): chat provider profiles accept
  `extra_headers` forwarded as default headers, and OpenRouter endpoints get default
  `HTTP-Referer` / title / categories attribution (env-overridable, explicit config wins) so
  AnkaLoop usage is attributed in OpenRouter rankings and analytics.

### Changed

- **Unified application session lifecycle** (`#44`): prompts across CLI, server, embedded client,
  Telegram, and delegated tasks now share canonical turn events, results, error envelopes,
  metrics, and queue ownership; the legacy message queue manager is deprecated.

### Fixed

- **Runtime and persistence reliability** (`#47`): observer failures no longer strand turns,
  synchronous tool cancellation has a bounded settle deadline, failed memory consolidation
  remains retryable without advancing its cursor, and session deletion shares the save lock.
  Telegram delivery hardened in step: typing indicators are bounded without duplicate sends,
  and non-retryable bad requests no longer loop through the retry path.
- **Strict, transactional patch application** (`#48`): `apply_patch` computes every operation
  before writing to disk so a partial failure leaves all files untouched; additions-only hunks
  reject missing anchors instead of silently appending, and fuzzy fallback matching verifies
  deletion lines against file content rather than trusting an arithmetic offset.
- **Bounded MCP bridge thread joins** (`#43`): `_run_coroutine_in_thread` gives up after a
  timeout and raises a tool execution error instead of hanging forever when a coroutine never
  completes.
- **Configuration and authorization enforcement** (`#44`): `edit_tool_enabled`, parent-scoped
  sub-agents, explicit hook fail-open/fail-closed behavior, and the complete Telegram client
  contract are now enforced.
- **Skill directory paths in docs** (`#41`): stale pre-rename `.amcp` paths in the skill-creator
  and session-cleanup SKILL.md examples and a `SkillManager` docstring aligned with the current
  `.ankaloop` layout.

---

## [0.14.0-rc.1] — 2026-08-17

First release under the **AnkaLoop** name (formerly AMCP).

### Added

- **AMCP → AnkaLoop rebrand**: PyPI package renamed `amcp-agent` → `ankaloop`; CLI entry points are now `anka` (recommended) and `ankaloop` (`amcp`/`amcp-agent` removed); module path migrated `src/amcp` → `src/ankaloop`; public classes renamed `AMCPConfig` → `AnkaloopConfig`, `AMCPClient` → `AnkaloopClient`, `AMCPClientError` → `AnkaloopClientError`; environment variables renamed `AMCP_*` → `ANKA_*` (no legacy fallback); hook exports expose `ANKA_*` env vars and the `$ANKA_PROJECT_DIR` placeholder.
- **Config and project directories renamed** (`#39`): user config dir `~/.config/amcp` → `~/.config/ankaloop`, project dir `.amcp/` → `.ankaloop/`, Telegram log `amcp.log` → `ankaloop.log`. New `src/ankaloop/constants.py` is the single source of truth (`CONFIG_DIR_NAME`, `PROJECT_DIR_NAME`); `ANKA_CONFIG_DIR_NAME=amcp` keeps legacy deployments on the old path for gradual migration.
- **AnkaLoop brand assets**: logo, mark, wordmark, and favicon SVG/PNG assets under `assets/brand/`.
- **VM and Kubernetes deployment recipes**: `deploy-vm/` (systemd service, supervisor and restart scripts, install script, env templates) and `deploy-k8s/` (kustomize manifests) for running AnkaLoop on a VM or in-cluster.
- **Release workflow prerelease handling**: rc/beta/alpha tags are now marked as GitHub prereleases.

### Fixed

- **Memory tags passed as a bare string** (`#38`): `"tags": "research"` no longer serializes character-by-character into `HISTORY.md` headers (`[r, e, s, e, a, r, c, h]`) or the SQLite events table; tags are normalized at every `append_history` entry point.
- **Prompt templates rebranded** (`#38`): `coder.md`, `coder_anthropic.md`, `explorer.md`, and `planner.md` open with the AnkaLoop identity instead of AMCP; the rendered prompt no longer depends on the git log block for the name.
- **Telegram `/skills` output** (`#40`): the listing now shows only skill names and status (full details via `/skills show <name>`), and oversized plain-text messages are split at newline boundaries using UTF-16 length so long command output no longer fails with `BadRequest: Message is too long`.
- **AgentBox deploy files rebranded**: `deploy-gmi/gmi-entrypoint.sh` reads `ANKA_*` env vars (previously failed on first boot against `ANKA_*`-only code); Dockerfile and registration manifest aligned.

### Changed

- **README refreshed for the AnkaLoop launch**: rewritten quick start, configuration, and deployment docs.
- **Deploy directory naming unified**: `deploy_k8s` → `deploy-k8s`, matching `deploy-vm`/`deploy-gmi`; local secret/env files untracked with example templates kept.

---

## [0.13.0] — 2026-08-16

### Added

- **Provider error classification and retry** (`#28`): structured `ProviderError` with type, retryability, and `retry_after`; agent-level exponential backoff with jitter for transient errors; partial-stream detection disables retry to prevent duplicate messages.
- **Persistent session timeline** (`#28`): `SessionTimelineStore` appends sanitized JSONL events per session with bounded retention (2000 events, 90% kept). All secrets and content fields are stripped via whitelist before persistence.
- **Server authentication** (`#28`): `validate_security()` refuses to start when auth is enabled without a key, or bound to a non-loopback address without auth. HTTP middleware uses constant-time comparison (`secrets.compare_digest`). WebSocket endpoints enforce auth on upgrade.
- **MCP tool-call pairing repair** (`#27`): traverses full exception chain (not just outermost) for `_is_tool_call_pairing_error`; MCP tools exposed under provider-safe function names.

### Fixed

- **Sub-agent task lifecycle** (`#28`): hardened ownership tracking and cancellation propagation for spawned sub-agents.
- **Agent runtime ownership and cancellation** (`#28`): deterministic turn cancellation with `TurnHandle`; `RuntimeClosedError` and `TurnCancelledError` for clean teardown.
- **Duplicate Telegram memory history** (`#28`): memory log entries no longer duplicated when Telegram delivery retries.
- **Gemini tool-call pairing** (`#27`): `_repair_tool_call_pairing` now synthesizes missing tool responses and drops orphaned results, preserving Gemini thought signatures.
- **Grep singular path** (`#26`): `grep` tool accepts a single `path` string (previously required a list).

---

## [0.12.0] — 2026-07-19

### Added

- **any-llm provider migration** (`#23`): LLM backend migrated from hand-rolled OpenAI client to [`any-llm-sdk`](https://pypi.org/project/any-llm-sdk/), adding first-class support for Anthropic Claude, Google Gemini, and any OpenAI-compatible endpoint. Provider selection is config-driven via `[chat.providers.<name>]`.
- **Telegram scheduled prompt loop**: in-process cron scheduler for recurring autonomous tasks, triggered by natural language or blueprint-based prompts. Store-backed persistence survives restarts.
- **Telegram memory dream loop**: `MemoryDreamer` periodically consolidates recent episodic events into long-term `MEMORY.md` using an LLM pass, discarding transient chatter and keeping durable facts.
- **Session transcript indexing**: `session_search` tool searches persisted conversation history across all sessions via SQLite FTS5.
- **Structured compaction summaries**: context compaction now produces structured summaries instead of flat text, improving follow-up turn quality.
- **Periodic memory review isolation**: memory review runs on a turn interval (`MEMORY_REVIEW_TURN_INTERVAL = 10`) without blocking the main tool loop.
- **Telegram session reset serialization**: `/new` and session abandonment are serialized to prevent race conditions between concurrent turns.
- **Frozen memory prompt context**: memory guidance text is frozen per-turn to avoid mid-turn drift.

### Changed

- **V2-only session schema** (`#24`): legacy V1 session files are no longer loaded; `SessionState` is now the canonical, recoverable representation. Session runtime unified with real cancellation and async execution.
- **Tool capabilities and workspace confinement** (`#24`): tools declare capabilities (read/write/execute); workspace boundaries enforced for file operations; session persistence hardened against partial writes.
- **Default model updated to GPT-5.5**: legacy `gpt-4o` references replaced throughout config defaults and model metadata.
- **Server and Telegram session queues aligned** (`#22`): both transports now use the same bounded-queue logic with consistent backpressure behavior.
- **Telegram `/schedule` command hidden** in favor of natural-language scheduling.
- **Built-in web providers hidden** from the model picker; users configure their own via `config.toml`.
- **Legacy REPL chat path removed**: `repl` read shortcut and legacy chat module cleaned up.

### Fixed

- **All mypy type errors resolved** (72 → 0): full type coverage across `src/amcp`.
- **Configured LLM base URLs preserved**: provider-specific `base_url` no longer overwritten by defaults.
- **Telegram typing indicator**: now stops correctly after response delivery (previously could persist).
- **CI compatibility with latest Ruff**: formatting and lint rules updated.

### Removed

- **ACP (Agent Client Protocol) integration** removed: AMCP no longer ships ACP server/client code. The HTTP/WebSocket API remains the primary remote interface.

---

## [0.11.1] — 2026-07-19

### Fixed

- Patch release with no user-facing changes; version bump to align PyPI publication.

---

## [0.11.0] — 2026-07-06

### Added

- **Telegram memory persistence** (`#21`): memories created in Telegram sessions are now flushed to persistent storage across sessions, not lost on restart.
- **Context usage in Telegram status** (`#20`): the Telegram status line now shows current context window utilization, giving visibility into compaction triggers.
- **Docker image published to GHCR** (`#18`): CI workflow builds and pushes the AMCP image to `ghcr.io/tao12345666333/amcp` on every tag and main push.
- **Telegram provider switching** (`#17`): `/model` command switches active LLM provider at runtime without restart.
- **Telegram sender photo support**: the `telegram-sender` skill and `telegram_send` tool can now send images.

### Fixed

- **Reasoning-only provider replies surfaced**: responses containing only reasoning content (no text body) are no longer silently dropped.
- **Context overflow guard**: LLM requests are checked against the model's context window before sending, preventing provider-side truncation errors.
- **Telegram Markdown rendering** (`#19`): Markdown responses now render correctly in Telegram using `telegramify-markdown`.
- **AMCP user agent on OpenAI clients**: custom `User-Agent` header set on all outbound LLM requests.

### Changed

- **Default provider switched to GMI Cloud** (`#4c1785b`): `gmi` with `openai/gpt-5.5` is the new out-of-box default.
- **Cron CLI commands removed**: scheduling is now handled by the Telegram scheduler and `config.toml` automation jobs.

---

## [0.10.1] — 2026-07-05

### Fixed

- **Bash tool limit raised** (`#13`): default `bash_tool_limit` increased to support longer autonomous tasks without manual override.
- **Project positioning refresh** (`#12`): README and docs updated to reflect the "runtime, not framework" positioning.

---

## [0.10.0] — 2026-01-19

### Added

- **Soul, identity, and persistent memory** with pre-compaction flush: `SOUL.md` and `IDENTITY.md` define the agent's durable persona; memory is flushed before context compaction to prevent loss.
- **SQLite + FTS5 persistent memory**: episodic events and declarative facts stored in `memory.db` with full-text search.
- **Telegram bot integration** (`#6`): full Telegram support with DM/group policies, pairing via one-time codes, topic/thread support, rate limiting, typing indicators, and bounded per-session queues.
- **In-process assistant scheduler**: cron-based autonomous task execution in Telegram mode, with blueprint-based and custom scheduled prompts.
- **First-class `TelegramSendTool`**: agent can send messages and photos directly via Telegram Bot API.
- **Web search and fetch tools**: built-in `web_search` and `web_fetch` work without external API keys.
- **Networked research skill**: multi-source web research with synthesis.
- **Skills system** (`#2`, `#3`): reusable skill definitions (Markdown + YAML frontmatter) with auto-triggers, parameters, hot reload, and `/skill:` command. Built-in `skill-creator` for self-evolution.
- **Slash commands**: TOML-based custom commands with `{{args}}`, `!{shell}`, and `@{file}` interpolation.
- **Heartbeat builtin skill**: file-driven periodic health checks and proactive task execution.
- **Multimedia message support** for Telegram: photos, audio, documents parsed and forwarded to the agent.
- **Unified interaction routing**: slash commands share a single routing layer across CLI, server, and Telegram.
- **Progressive context view (Phase 9 MVP)**: tools and skills loaded dynamically based on relevance scoring and context budget.

### Changed

- **Bash tool promoted to always tier**: available from the first turn without progressive loading.
- **Project documentation refreshed**: README, contributing guide, and project structure docs updated.
- **License unified to Apache-2.0**.

### Fixed

- **Telegram session isolation after failures**: failed sessions are quarantined rather than blocking the chat.
- **Model config propagation**: `model_config` now correctly flows to context window resolution; default raised to 200K.
- **Thread safety for `TodoTool` and global tool registry**.

### Removed

- **Daemon process management**: removed in favor of Docker/systemd for production deployments.
- **Toad TUI support**: removed to reduce surface area.
- **Legacy `jobs` system**: replaced by `config.toml` automation and the Telegram scheduler.

---

## [0.9.0] — 2026-01-07

### Added

- **Client-Server architecture (Phase 2-3)**: FastAPI HTTP/WebSocket server with streaming, SSE events, session management, and a Python client SDK (`embedded`, `http_client`, `ws_client` transports).
- **Live rendering**: streaming responses rendered incrementally in the CLI.

---

## [0.8.0] — 2026-01-05

### Added

- **Toad TUI option** (`#1`): optional terminal UI mode.

### Fixed

- **72 mypy type checking errors resolved**.

---

## [0.7.0] — 2026-01-02

### Added

- **Indentation-aware file reading mode**: `read_file` supports anchor-based context expansion around functions and classes.
- **Installation instructions** improved in README.

### Fixed

- **`readfile` indexing bug**.

---

## [0.6.0] — 2025-12-29

### Added

- **Skills and commands system**: extensible agent capabilities via skill definitions and slash commands.
- **`apply_patch` tool**: diff-based patching for efficient multi-line edits.

---

## [0.5.0] — 2025-12-27

### Added

- **Hooks system**: configurable `PreToolUse`, `PostToolUse`, `UserPromptSubmit`, `SessionStart`, `SessionEnd`, `Stop`, and `PreCompact` hooks via TOML or JSON.

---

## [0.4.0] — 2025-11-30

### Added

- Initial public release: core agent engine, built-in tools (`read_file`, `grep`, `bash`, `write_file`), TOML configuration, CLI interface, and Dockerfile.

[Unreleased]: https://github.com/tao12345666333/ankaloop/compare/v0.21.0...HEAD
[0.21.0]: https://github.com/tao12345666333/ankaloop/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/tao12345666333/ankaloop/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/tao12345666333/ankaloop/compare/v0.18.8...v0.19.0
[0.18.8]: https://github.com/tao12345666333/ankaloop/compare/v0.18.7...v0.18.8
[0.18.7]: https://github.com/tao12345666333/ankaloop/compare/v0.18.6...v0.18.7
[0.18.6]: https://github.com/tao12345666333/ankaloop/compare/v0.18.5...v0.18.6
[0.18.5]: https://github.com/tao12345666333/ankaloop/compare/v0.18.4...v0.18.5
[0.18.4]: https://github.com/tao12345666333/ankaloop/compare/v0.18.3...v0.18.4
[0.18.3]: https://github.com/tao12345666333/ankaloop/compare/v0.18.2...v0.18.3
[0.18.2]: https://github.com/tao12345666333/ankaloop/compare/v0.18.1...v0.18.2
[0.18.1]: https://github.com/tao12345666333/ankaloop/compare/v0.18.0...v0.18.1
[0.18.0]: https://github.com/tao12345666333/ankaloop/compare/v0.17.1...v0.18.0
[0.17.1]: https://github.com/tao12345666333/ankaloop/compare/v0.17.0...v0.17.1
[0.17.0]: https://github.com/tao12345666333/ankaloop/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/tao12345666333/ankaloop/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/tao12345666333/ankaloop/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/tao12345666333/ankaloop/compare/v0.14.0-rc.1...v0.14.0
[0.14.0-rc.1]: https://github.com/tao12345666333/ankaloop/compare/v0.13.0...v0.14.0-rc.1
[0.13.0]: https://github.com/tao12345666333/ankaloop/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/tao12345666333/ankaloop/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/tao12345666333/ankaloop/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/tao12345666333/ankaloop/compare/v0.10.1...v0.11.0
[0.10.1]: https://github.com/tao12345666333/ankaloop/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/tao12345666333/ankaloop/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/tao12345666333/ankaloop/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/tao12345666333/ankaloop/compare/v0.7.3...v0.8.0
[0.7.0]: https://github.com/tao12345666333/ankaloop/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/tao12345666333/ankaloop/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/tao12345666333/ankaloop/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/tao12345666333/ankaloop/releases/tag/v0.4.0
