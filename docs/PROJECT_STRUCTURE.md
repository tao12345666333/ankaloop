# Project Structure

## Overview

AnkaLoop uses a `src/` layout with clear separation between the CLI/interactive runtime, the
HTTP/WebSocket server, the client SDKs, and optional integrations.

```text
ankaloop/
├── src/ankaloop/                 # Main package source code
│   ├── __init__.py
│   ├── __main__.py               # python -m ankaloop entry point
│   ├── _version.py               # Package version constant
│   ├── cli.py                    # Typer CLI commands (anka)
│   ├── agent.py                  # Agent orchestration and tool loop
│   ├── agent_spec.py             # Agent specifications and template resolution
│   ├── multi_agent.py            # Built-in agent registry (coder, explorer, planner, ...)
│   ├── runtime.py                # Turn handles, events, and error envelopes
│   ├── tools.py                  # Built-in tools and tool registry
│   ├── apply_patch.py            # Diff-based apply_patch parser and applier
│   ├── config.py                 # TOML configuration loading/saving
│   ├── context_builder.py        # System prompt and context assembly
│   ├── compaction.py             # Context compaction
│   ├── hooks.py                  # Lifecycle hooks
│   ├── interaction.py            # Shared slash-command routing
│   ├── commands.py               # Slash command manager and built-ins
│   ├── skills.py                 # Skill discovery and management
│   ├── memory.py                 # Long-term memory orchestration
│   ├── memory_http.py            # Remote memory backend client
│   ├── mcp_client.py             # MCP server connections
│   ├── mcp_discovery.py          # On-demand MCP tool discovery
│   ├── models_db.py              # Model metadata database
│   ├── project_rules.py          # AGENTS.md project rules
│   ├── readfile.py               # File reading utilities
│   ├── acp/                      # Agent Client Protocol server (optional extra)
│   ├── builtin_skills/           # Skills shipped with the package
│   ├── client/                   # Embedded, HTTP, and WebSocket clients
│   ├── prompts/                  # PromptManager and prompt templates
│   ├── progressive/              # Progressive context/tool/skill views
│   ├── server/                   # FastAPI HTTP/WebSocket server and routes
│   ├── telegram/                 # Telegram bot integration (optional extra)
│   └── tracing/                  # OpenTelemetry tracing (optional extra)
│
├── tests/                        # Pytest suite
│   └── conftest.py               # Shared fixtures
│
├── docs/                         # Documentation
│   ├── QUICK_START.md            # Getting started guide
│   ├── PROJECT_STRUCTURE.md      # This file
│   ├── apply-patch.md            # Patch tool reference
│   ├── hooks.md                  # Hooks system reference
│   ├── memory.md                 # Memory backends and HTTP API contract
│   ├── prompts.md                # Prompt template system reference
│   ├── skills-and-commands.md    # Skills and slash commands
│   ├── tracing.md                # OpenTelemetry tracing guide
│   ├── api/                      # HTTP, WebSocket, and SSE API reference
│   ├── architecture/             # Current client/server architecture
│   └── design/                   # Internal historical design docs
│
├── deploy/                       # Docker, Kubernetes, VM, and GMI deployment files
├── examples/                     # Example agents, commands, hooks, skills, and plugins
├── scripts/                      # Utility scripts (TypeScript type generation, selftests)
├── assets/                       # Brand assets
├── .github/workflows/            # CI, Docker image, and release workflows
│
├── pyproject.toml                # Project metadata and dependencies
├── uv.lock                       # Locked dependency versions for uv
├── pytest.ini                    # Pytest configuration and markers
├── Makefile                      # Common development tasks
├── .pre-commit-config.yaml       # Pre-commit hooks
├── .ruff.toml                    # Ruff linter/formatter configuration
├── README.md
├── CONTRIBUTING.md
├── CHANGELOG.md
└── AGENTS.md                     # Guidance for agents working in this repo
```

## Key Design Decisions

### 1. Source Layout (`src/` layout)
- Prevents accidental imports of uninstalled code
- Clear separation between source and tests
- Recommended by PyPA

### 2. Testing
- Uses pytest for testing
- Fixtures in `conftest.py` for reusability
- Coverage reporting with pytest-cov
- Tests marked `llm` call live model providers; exclude them with `pytest -m "not llm"`

### 3. Code Quality
- Ruff for linting and formatting (configuration in `.ruff.toml`)
- Type hints encouraged (mypy for type checking)
- Pre-commit hooks for automated checks

### 4. CI/CD
- GitHub Actions for automated testing
- Matrix testing across Python 3.11, 3.12, 3.13
- Automated coverage reporting

### 5. Configuration
- `pyproject.toml` as package metadata source of truth
- Optional extras: `acp`, `telegram`, `tracing`, and `dev`
- Runtime configuration in `~/.config/ankaloop/config.toml`; project extensions (commands,
  hooks, memory, skills) live under `.ankaloop/`

## Development Workflow

1. **Setup**: `uv sync --extra dev --extra telegram` or `pip install -e ".[dev,telegram]"`
2. **Test**: `make test` or `pytest -m "not llm"`
3. **Lint**: `make lint` or `ruff check src/ tests/`
4. **Format**: `make format` or `ruff format src/ tests/`
5. **Type check**: `make type-check` or `mypy src/ankaloop --ignore-missing-imports`
6. **Coverage**: `make test-cov`

## Module Responsibilities

- **cli.py**: Command-line interface, argument parsing, interactive loop
- **agent.py**: Core agent logic, tool loop, provider retries
- **agent_spec.py / multi_agent.py**: Agent definitions, built-in agents, subagent specs
- **tools.py**: Built-in tool implementations and registry
- **apply_patch.py**: Patch parsing and application
- **config.py**: Configuration loading, decoding, and encoding
- **context_builder.py / compaction.py**: Prompt/context assembly and compaction
- **mcp_client.py / mcp_discovery.py**: MCP connections and on-demand tool discovery
- **server/**: FastAPI app, routes, session manager, SSE and WebSocket transports
- **client/**: Embedded, HTTP, and WebSocket client used by the CLI and SDK
- **acp/**: ACP stdio server for editor clients
- **progressive/**: Progressive tool, skill, and context views
- **prompts/**: Prompt template rendering and model-family selection
- **telegram/**: Telegram bot, handlers, scheduler, and tools
- **tracing/**: OpenTelemetry span instrumentation and content capture
