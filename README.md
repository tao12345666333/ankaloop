<p align="center">
  <img src="assets/brand/ankaloop-wordmark.svg" alt="AnkaLoop" width="700">
</p>

<p align="center">
  <strong>A batteries-included coding-agent runtime that keeps working across terminals,
  servers, and Telegram.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/ankaloop/"><img src="https://img.shields.io/pypi/v/ankaloop?label=PyPI&color=1488ff" alt="PyPI version"></a>
  <a href="https://pypi.org/project/ankaloop/"><img src="https://img.shields.io/pypi/pyversions/ankaloop?color=0957f5" alt="Supported Python versions"></a>
  <a href="https://github.com/tao12345666333/ankaloop/actions/workflows/ci.yml"><img src="https://github.com/tao12345666333/ankaloop/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/license-Apache--2.0-22dff3" alt="Apache-2.0 license"></a>
  <a href="https://github.com/tao12345666333/ankaloop/stargazers"><img src="https://img.shields.io/github/stars/tao12345666333/ankaloop?style=flat&color=1488ff" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#why-ankaloop">Why AnkaLoop</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="docs/QUICK_START.md">Docs</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

AnkaLoop is for developers who want a useful coding agent now—not another framework to assemble.
It combines a capable tool loop, persistent context, multi-agent delegation, skills, memory, MCP,
hooks, and automation in one Python package that you can run locally or self-host.

```bash
python -m pip install ankaloop
# or: uv tool install ankaloop
anka init
anka
```

## Why AnkaLoop

- **Useful on the first run** — read, search, edit, patch, and execute code with built-in tools.
- **Persistent by design** — sessions, searchable history, project rules, and long-term memory
  survive beyond a single prompt.
- **One runtime, multiple surfaces** — use the same agent from the CLI, an HTTP/WebSocket server,
  or Telegram.
- **Built for real tasks** — context compaction, progress events, cancellation, bounded tool use,
  and provider retries make long-running work observable and controllable.
- **Multi-agent without plumbing** — delegate focused work to built-in explorer, planner, and coder
  agents.
- **Open and extensible** — add MCP servers, reusable skills, slash commands, hooks, and custom
  agent specifications without replacing the built-in experience.
- **Provider-flexible** — connect to OpenAI, Anthropic, GMI, or any OpenAI-compatible endpoint.

## Quick start

AnkaLoop requires **Python 3.11+** and credentials for a supported model provider.

### Install from PyPI

```bash
# Install the latest stable release (with pip)
python -m pip install ankaloop

# Or install with uv
uv tool install ankaloop

# Configure a provider, then start in the current project
anka init
anka

# Or run one task and exit
anka --once "summarize this repository and suggest the next test to run"
```

The package installs both `anka` (recommended) and `ankaloop` commands.

### Run without installing

```bash
uvx ankaloop init
uvx ankaloop
```

### Install optional Telegram support

```bash
python -m pip install "ankaloop[telegram]"
# or: uv tool install "ankaloop[telegram]"
anka telegram setup
```

## What is included

| Area | Capabilities |
| --- | --- |
| **Coding loop** | File reading and search, patching and writing, shell execution, planning, todos, and subagent tasks |
| **Context** | Persistent sessions, `AGENTS.md` rules, progressive loading, and smart compaction |
| **Memory** | Durable facts, episodic history, persona files, and full-text session search |
| **Agents** | Built-in `coder`, `explorer`, `planner`, and `focused_coder` roles |
| **Interfaces** | Rich terminal UI, FastAPI HTTP/WebSocket server, ACP for other clients (T3 Code, Paseo, Lody, Zed, etc.), and Telegram bot |
| **Research** | Built-in web search/fetch plus MCP integration over stdio and HTTP/SSE |
| **Extensions** | Skills, slash commands, hooks, custom YAML agent specs, and an event bus |
| **Automation** | Cron-scheduled skills and Telegram prompts, plus one-shot runs for external schedulers |
| **Observability** | OpenTelemetry traces (GenAI semantic conventions) for turns, model calls, tools, hooks, and subagents |

## How it fits together

```text
 CLI ───────────────┐
 HTTP / WebSocket ──┼──▶ Agent runtime ──▶ Tools / MCP ──▶ Your project
 ACP (editors) ─────┤         │
 Telegram ──────────┘         ├── Sessions & memory
                              ├── Skills & project rules
                              └── Subagents
```

All interfaces use the same core runtime. Conversation state is persistent, while project rules,
skills, and memory provide context across requests.

## Usage

```bash
# Chat and one-shot tasks
anka
anka --once "create a hello.py file"
anka -t explorer --once "find all TODO comments"
anka --agent path/to/agent.yaml

# Sessions and agents
anka --session my-session
anka --list-sessions
anka --list-types
anka --clear

# MCP
anka mcp tools --server custom
anka mcp call --server custom --tool example_tool --args '{"query":"rust async"}'

# Server and remote client
anka serve
anka attach http://localhost:8080

# ACP agent for editor clients
anka acp serve

# Telegram
anka telegram setup
anka telegram start
```

Run `anka --help` or `anka <command> --help` for the complete command reference.

## Configuration

Run `anka init` for the interactive provider wizard. Configuration lives in
`~/.config/ankaloop/config.toml`. Set `ANKA_CONFIG_DIR_NAME=amcp` to keep the legacy
`~/.config/amcp/` path from pre-rebrand deployments.

### OpenAI-compatible endpoint

```toml
[chat]
active_provider = "primary"

[chat.providers.primary]
api_type = "openai"
base_url = "https://api.example.com/v1"
model = "provider/model-name"
reasoning_effort = "high"
# Levels this provider accepts; ACP clients render these in their reasoning picker.
reasoning_effort_options = ["low", "high", "max"]
```

Keep credentials out of version control and provide the key through the environment:

```bash
export OPENAI_API_KEY="your-api-key"
anka --once "explain the architecture of this repository"
```

You can define multiple `[chat.providers.<name>]` profiles. Telegram administrators can list them
with `/models` and switch the active profile with `/model use <name>`.

<details>
<summary><strong>Runtime and tool settings</strong></summary>

```toml
[chat]
request_timeout_seconds = 120
max_retries = 2
retry_base_delay_seconds = 0.5
# Reasoning effort for models that support it:
# none | minimal | low | medium | high | xhigh | max (unset or "auto" = provider default).
# Can also be set per provider profile or through ANKA_REASONING_EFFORT.
# Provider profiles can additionally declare reasoning_effort_options; ACP
# clients expose that list as a per-session picker.
reasoning_effort = "high"
# Keep model reasoning on a separate channel (default): stream APIs emit `reasoning`
# frames and responses carry `reasoning_content`. Set true to restore the legacy
# behavior of folding reasoning into the message content.
reasoning_as_content = false
# Replay each assistant message's reasoning_content in conversation history.
# Off by default: providers ignore a replayed reasoning trace, so sending it only
# inflates prompt tokens. Enable (usually per provider profile) only for providers
# that reject requests lacking it.
requires_reasoning_echo = false
# Prompt cache policy: "auto" | "off" | "short" | "long" (can also be set per
# provider profile). "auto" injects Anthropic ephemeral cache breakpoints and sends
# OpenAI prompt_cache_key on official OpenAI endpoints; "long" requests 1h TTL
# where supported.
prompt_cache = "auto"
tool_loop_limit = 300
bash_tool_limit = 100
default_max_lines = 400
# Restrict read_file to these roots; relative paths resolve from the working directory.
# read_roots = [".", "/path/to/docs"]
mcp_tools_enabled = true
# Optional subset of configured MCP servers to expose (default: all).
# mcp_servers = ["local"]
write_tool_enabled = true
edit_tool_enabled = true
sync_tool_settle_timeout_seconds = 2.0
default_agent = "coder"

[context]
progressive_tools = true
progressive_skills = true
response_ratio = 0.30
# Keep system prompt and exposed tool list stable within each compaction
# checkpoint generation so provider KV caches stay warm across turns.
freeze_prompt_prefix = true
# Headroom reserved below the model's context window before auto-compaction runs.
compact_reserve_tokens = 20000
# Token budget of recent turns/messages preserved verbatim after compaction.
compact_keep_recent_tokens = 20000
# Optional absolute working-window cap (tokens); when set, auto-compaction
# triggers at min(cap, context_window - compact_reserve_tokens).
# auto_compact_threshold_tokens = 120000
```

</details>

<details>
<summary><strong>MCP servers</strong></summary>

```toml
# HTTP/SSE transport
[servers.remote]
url = "https://example.com/mcp"
description = "Web research and scraping tools"  # optional; shown in the MCP server directory

# stdio transport
[servers.local]
command = "npx"
args = ["-y", "@some/mcp-server"]
```

Configured tools are exposed as `mcp__<server>__<tool>`. Tool names are normalized for providers
with strict function-name requirements.

AnkaLoop lists configured MCP servers in the system prompt and provides a `search_mcp_tools` tool
so the model can discover and activate their tools on demand. Activated tools become callable in
the same turn and remain pinned for later turns. To expose or hide a server's tools permanently,
set per-server wildcard tier overrides under `[context]`:

```toml
[context.tool_tiers]
"mcp__context__*" = "always"   # or "hidden"
```

</details>

<details>
<summary><strong>Tracing (OpenTelemetry)</strong></summary>

```toml
[tracing]
enabled = true
exporter = "otlp"                  # or "console"
endpoint = "http://localhost:4318"
capture_content = false            # opt in to record prompts / tool arguments
```

Install the exporter with `pip install "ankaloop[tracing]"`. Standard `OTEL_*` environment
variables override the TOML values. See the [tracing guide](docs/tracing.md).

</details>

<details>
<summary><strong>Web search and fetch providers</strong></summary>

`web_search` and `web_fetch` work with no configuration. In `auto` mode they try Exa, then
Firecrawl, then Context.dev, and fall through to the next provider when one fails:

| Provider | Keyless | Notes |
|----------|---------|-------|
| Exa | ✅ | MCP at `mcp.exa.ai`; skipped when domain filters are set |
| Firecrawl | ✅ | MCP at `mcp.firecrawl.dev`; `FIRECRAWL_API_KEY` switches to the REST API |
| Context.dev | ✅ | REST at `api.context.dev`; keyless search returns titles, URLs, and descriptions, and keyless scrape returns page Markdown. Per-result search Markdown needs a key |

Pass `backend` (`auto`, `exa`, `firecrawl`, `context.dev`) to `web_search` or `web_fetch` to
pick one provider. API keys raise provider limits and unlock the options keyless requests
refuse; each is read from the environment:

```bash
export FIRECRAWL_API_KEY="fc-..."     # Firecrawl REST instead of the keyless MCP tier
export CONTEXT_DEV_API_KEY="ctx-..."  # keyless limits lifted, per-result Markdown enabled
```

The Context.dev endpoint can be redirected with `ANKA_CONTEXT_DEV_API_URL` or
`CONTEXT_DEV_API_URL` (the keyless default is `https://api.context.dev/v1`), matching the
`ANKA_FIRECRAWL_API_URL` / `ANKA_EXA_MCP_URL` overrides.

</details>

See the [quick-start guide](docs/QUICK_START.md), [skills and commands guide](docs/skills-and-commands.md),
[hooks guide](docs/hooks.md), and [tracing guide](docs/tracing.md) for more configuration examples.

## Multi-agent runtime

| Agent | Mode | Purpose |
| --- | --- | --- |
| `coder` | Primary | General coding agent with write access and delegation |
| `explorer` | Subagent | Fast, read-only codebase exploration |
| `planner` | Subagent | Read-only analysis and implementation planning |
| `focused_coder` | Subagent | Bounded implementation of a specific change |

Select an agent with `anka -t <name>`. Primary agents can use the `task` tool to delegate
independent work to subagents.

## Skills, commands, and hooks

- **Skills** inject reusable instructions and resources only when relevant.
- **Slash commands** turn repeatable prompts into `/command` shortcuts with arguments, shell output,
  and file references.
- **Hooks** validate, modify, block, or audit tool calls before and after execution.

Project extensions live under `.ankaloop/`:

```text
.ankaloop/
├── commands/       # TOML slash commands
├── hooks.toml      # pre/post tool hooks
├── memory/         # project knowledge
└── skills/         # reusable SKILL.md packages
```

## Self-hosted server

```bash
anka serve                         # loopback only, http://localhost:8080
anka serve --host 0.0.0.0          # requires authentication
anka attach https://agent.example  # connect from another terminal
```

The server exposes session, prompt, streaming, cancellation, timeline, tool, and agent APIs. Visit
`/docs` on a running server for its OpenAPI interface.

Non-loopback binds require a server API key. Configure `[server.auth]` or pass `--api-key`; deploy
behind TLS or a trusted reverse proxy.

<details>
<summary><strong>Docker</strong></summary>

```bash
docker build -f deploy/docker/Dockerfile -t ankaloop .

# Safe loopback-only default
docker run -it ankaloop

# Expose with authentication
docker run -p 8080:8080 \
  -e ANKA_HOST=0.0.0.0 \
  -e ANKA_API_KEY=replace-with-a-secret \
  ankaloop
```

</details>

For protocol details, see the [client/server architecture](docs/architecture/client-server.md).

## Editor integration (ACP)

AnkaLoop can run as an [Agent Client Protocol](https://agentclientprotocol.com/) agent, so
editors and agent clients that speak ACP — Zed, T3 Code, and others — can drive it directly.

```bash
python -m pip install "ankaloop[acp]"
anka acp serve                     # JSON-RPC over stdio
anka acp serve --agent explorer    # pick a built-in agent type or agent spec
```

The client launches the command; AnkaLoop keeps using its own model, tools, skills, and
sessions. Register it as a custom agent, for example in Zed's `settings.json`:

```json
{
  "agent_servers": {
    "AnkaLoop": { "type": "custom", "command": "anka", "args": ["acp", "serve"] }
  }
}
```

Each ACP session maps to one AnkaLoop session: prompts stream text, reasoning, tool calls, and
context usage back to the client, `session/load` replays the stored conversation, cancelling a
prompt stops the running turn, and `session/close` releases live resources while keeping the
stored history available for a later load.

When the active provider declares `reasoning_effort_options`, ACP clients can also show a
per-session reasoning effort picker. Changing it only affects that session and is persisted with
the session metadata; the global provider configuration stays untouched.

## Telegram

The optional Telegram integration supports direct messages, groups and topics, allowlists,
pairing, streaming responses, bounded queues, cancellation, and session switching.

```bash
python -m pip install "ankaloop[telegram]"
anka telegram setup
anka telegram start
```

Shared commands include `/new`, `/clear`, `/cancel`, `/session list`, and
`/session switch <id>`.

## Install from source

```bash
git clone https://github.com/tao12345666333/ankaloop.git
cd ankaloop

uv sync --extra dev --extra telegram
source .venv/bin/activate
```

Run the local quality suite:

```bash
ruff format --check src tests
ruff check src tests
mypy src/ankaloop --ignore-missing-imports
python -m pytest -q -m "not llm"
```

Tests marked `llm` make live provider calls and require credentials. See
[CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## Deployment

- Run the FastAPI server directly or package it with the included
  [Dockerfile](deploy/docker/Dockerfile).
- Use the provided examples for [Docker](deploy/docker/), [Kubernetes](deploy/k8s/),
  [VM deployments](deploy/vm/), and [GMI Cloud](deploy/gmi/).
- [Deploy AnkaLoop on GMI Cloud](https://console.gmicloud.ai/user-console/ie/agentbox/browse-agents/ankaloop)
  or use the maintainer's optional [referral link](https://console.gmicloud.ai/ref/KP3NWZV4).

## Project status

AnkaLoop is under active development. Feedback,
bug reports, documentation improvements, and focused pull requests are welcome.

- [Open an issue](https://github.com/tao12345666333/ankaloop/issues)
- [Read the contributing guide](CONTRIBUTING.md)
- If AnkaLoop is useful to you, consider starring the repository so more developers can find it.

## License

Licensed under the [Apache License 2.0](LICENSE).
