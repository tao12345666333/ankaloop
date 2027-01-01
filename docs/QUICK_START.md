# Quick Start Guide

## For Users

### Prerequisites

- Python 3.11 or newer
- Credentials for a supported model provider, or access to an OpenAI-compatible endpoint

### Install and run

```bash
python -m pip install ankaloop
anka init
anka

# Run one task and exit
anka --once "summarize this repository"
```

`ankaloop` is the package name. Installation provides the `anka` command (recommended) and
the `ankaloop` command. The initialization wizard stores configuration in
`~/.config/ankaloop/config.toml`. Alternatively, run without installing via `uvx ankaloop init`
and `uvx ankaloop`.

Telegram support is optional: `python -m pip install "ankaloop[telegram]"`. Provider support,
including Anthropic, is included in the base package.

### Terminal integration (Herdr / OSC 7501)

Terminal hosts such as [Herdr](https://herdr.dev) list running agents in a sidebar panel, but
only for programs that report their state with the *Program Status Protocol* (OSC 7501). The
interactive CLI reports it, so AnkaLoop appears in that panel with the right state:

| Moment | Reported state |
|--------|----------------|
| waiting for your input (including startup) | `idle` |
| a turn is running | `working` (message `thinking`) |
| a turn failed | `error` |
| you exit the interactive session | `done`, then `clear` |

The sequence is written directly to `/dev/tty` (never to stdout, so piped or captured output is
unaffected) and is silently skipped when there is no controlling terminal, on Windows, or when
writes fail. Other terminals ignore unknown OSC sequences.

To turn reporting off, set `ANKALOOP_PROGRAM_STATUS` to `0`, `false`, `off`, `no`, or
`disabled`:

```bash
ANKALOOP_PROGRAM_STATUS=0 anka
```

To give the entry a custom name and icon in Herdr, register the `ankaloop` program in
`~/.config/herdr-app/programs.json`. One-shot runs (`--once`) do not report a status.

## Steering an active turn

The runtime offers three distinct ways to handle new user input:

- **Queue** waits for the current turn to finish, then starts a new turn.
- **Cancel** aborts the current turn and rolls back its uncommitted conversation state.
- **Steer** adds an instruction to the active turn without restarting it.

Call `agent.steer(message)` from the thread or task controlling the agent. It returns `True` when
accepted, or `False` when no turn is active. Accepted instructions are delivered in FIFO order as
user messages immediately before the next LLM request, after the preceding tool batch has finished.
Existing tool calls and results remain in context, and delivered instructions are persisted with
the completed turn. Empty messages raise `ValueError`.

```python
accepted = agent.steer("Use pytest instead of unittest")
```

An instruction that arrives after the turn's last LLM request (for example while the final answer
is in flight) starts a follow-up turn with the instruction as its user message, so an accepted
steer is never dropped; the original turn completes with its own response first. Instructions
still queued when a turn fails or is cancelled are reported with a `message.steer_undelivered`
event instead of being discarded silently.

Steering does not interrupt an in-flight LLM request or tool call. Transports and user interfaces
can build on this runtime API; no separate UI command is required.

For a remote `anka serve` session, use `POST /api/v1/sessions/{session_id}/steer` with
`{"content": "..."}`. The response contains `accepted: true` when an active turn accepted the
instruction, or `accepted: false` when no turn is active. Empty instructions return **400**
(`EMPTY_STEER`), and an unknown session returns **404** (`SESSION_NOT_FOUND`). The Python
`HTTPClient.steer(session_id, content)` method returns the same acceptance boolean.

## For Contributors

### 1. Clone and Setup
```bash
git clone https://github.com/tao12345666333/ankaloop.git
cd ankaloop

# Install with development and Telegram dependencies (needed to collect the full test suite)
pip install -e ".[dev,telegram]"

# Or using uv (recommended)
uv sync --extra dev --extra telegram
source .venv/bin/activate
```

### 2. Install Pre-commit Hooks
```bash
pre-commit install
```

### 3. Run Tests
```bash
# Quick test
make test

# With coverage report
make test-cov

# Specific test file
pytest tests/test_tools.py -v
```

### 4. Code Quality Checks
```bash
# Lint code
make lint

# Auto-format code
make format

# Type check
make type-check

# Run all checks
make format && make lint && make type-check && make test
```

### 5. Development Workflow
```bash
# 1. Create a feature branch
git checkout -b feature/my-feature

# 2. Make changes and test
make test

# 3. Format and lint
make format
make lint

# 4. Commit (pre-commit hooks will run automatically)
git add .
git commit -m "feat: add new feature"

# 5. Push and create PR
git push origin feature/my-feature
```

## Common Tasks

### Adding a New Test
```python
# tests/test_myfeature.py
import pytest
from ankaloop.myfeature import MyClass

def test_my_feature():
    obj = MyClass()
    result = obj.do_something()
    assert result == expected_value
```

### Adding a New Tool
```python
# src/ankaloop/tools.py
class MyNewTool(BaseTool):
    @property
    def name(self) -> str:
        return "my_tool"
    
    @property
    def description(self) -> str:
        return "Description of what this tool does"
    
    def execute(self, **kwargs) -> ToolResult:
        # Implementation
        return ToolResult(success=True, content="result")
```

### Running CI Locally
```bash
# Run the same checks as CI
make lint
make type-check
make test-cov
```

## Troubleshooting

### Tests Failing
```bash
# Run with verbose output
pytest -vv

# Run specific test
pytest tests/test_tools.py::test_read_file_tool -v

# Show print statements
pytest -s
```

### Import Errors
```bash
# Reinstall in editable mode
pip install -e .
```

### Pre-commit Issues
```bash
# Update hooks
pre-commit autoupdate

# Run manually
pre-commit run --all-files
```
