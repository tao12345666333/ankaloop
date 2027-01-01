# AnkaLoop Prompt Templates

AnkaLoop renders agent system prompts from Markdown templates. The prompt system supports:

- Structured prompt sections (`<core_rules>`, `<workflow>`, `<environment>`, ...)
- Model-specific template variants (for example `coder_anthropic.md`)
- Dynamic environment injection (working directory, git status, date, available tools)
- Skills and memory sections
- Custom template variables

## Directory Structure

```text
src/ankaloop/prompts/
├── __init__.py          # Exports PromptManager, PromptContext, get_prompt_manager
├── manager.py           # PromptManager, PromptContext, ModelFamily
└── templates/           # Prompt template files
    ├── coder.md             # Default coder prompt
    ├── coder_anthropic.md   # Claude-specific coder variant
    ├── explorer.md          # Explorer subagent template
    ├── planner.md           # Planner subagent template
    ├── initialize.md        # Repository analysis / AGENTS.md generation prompt
    └── compact.md           # Context compaction instructions
```

## Usage

### Basic Usage

```python
from ankaloop.prompts import PromptContext, get_prompt_manager

context = PromptContext.from_environment(
    working_dir="/path/to/project",
    model_name="claude-sonnet-4-20250514",
    available_tools=["read_file", "grep", "bash"],
    skills_xml="<skills>...</skills>",
    memory_files=[{"path": "AGENTS.md", "content": "..."}],
)

pm = get_prompt_manager()
prompt = pm.get_system_prompt(context, template_name="coder")
```

`PromptContext.from_environment` detects the platform, current date, and git information
(current branch, short status, recent commits) from `working_dir`.

### Model Family Detection

The model name selects a model family. When rendering `template_name`, the manager first looks
for `<template_name>_<model_family>.md`, then falls back to `<template_name>.md`, and finally to
the built-in default coder prompt.

| Model name contains | Model family | Template lookup for `coder` |
|---------------------|--------------|-----------------------------|
| `claude`, `anthropic` | `ANTHROPIC` | `coder_anthropic.md` (exists) |
| `gpt`, `o1`, `o3`, `openai` | `OPENAI` | falls back to `coder.md` |
| `gemini`, `palm` | `GEMINI` | falls back to `coder.md` |
| `qwen` | `QWEN` | falls back to `coder.md` |
| `deepseek` | `DEEPSEEK` | falls back to `coder.md` |
| anything else | `DEFAULT` | falls back to `coder.md` |

`coder_anthropic.md` is currently the only model-specific template shipped with the package.

### Getting a Subagent Spec

```python
from ankaloop.agent_spec import get_subagent_spec

explorer_spec = get_subagent_spec(
    template_name="explorer",
    working_dir="/path/to/project",
    available_tools=["read_file", "grep", "glob", "think"],
)
```

`get_subagent_spec` renders the named template and returns a `ResolvedAgentSpec` with
`mode=SUBAGENT`, `max_steps=50`, and `can_delegate=False`. `get_default_agent_spec` uses the
`coder` template for the default primary agent.

### Listing Available Templates

```python
from ankaloop.agent_spec import list_available_templates

templates = list_available_templates()
# ['coder', 'coder_anthropic', 'compact', 'explorer', 'initialize', 'planner']
```

## Template Variables

Templates are rendered with Python's `string.Template` syntax. The following variables are
always provided by `PromptManager`:

| Variable | Description |
|----------|-------------|
| `${working_dir}` | Current working directory |
| `${platform}` | Operating system (`linux`, `darwin`, `windows`, ...) |
| `${date}` | Current date (`YYYY-MM-DD`) |
| `${is_git_repo}` | `"yes"` or `"no"` |
| `${git_branch}` | Current git branch |
| `${git_status}` | Git short status summary (`"clean"` when there are no changes) |
| `${git_recent_commits}` | Last three commits, one per line |
| `${available_tools}` | Available tool names, comma-separated |
| `${tools_list}` | Available tool names as a Markdown bullet list |
| `${skills_section}` | Rendered skills XML section |
| `${memory_section}` | Rendered memory files section |

Additional values can be passed through `PromptContext.custom_vars`; they are substituted as
`${name}`. Unknown placeholders are left untouched.

## Conditional Sections

Templates support three conditional blocks:

```markdown
{{if is_git_repo}}
Git branch: ${git_branch}
{{end}}

{{if skills}}
${skills_section}
{{end}}

{{if memory}}
${memory_section}
{{end}}
```

- `{{if is_git_repo}}` includes the block only inside a git repository.
- `{{if skills}}` includes the block when `skills_xml` is non-empty.
- `{{if memory}}` includes the block when `memory_files` is non-empty.

When `skills_xml` or `memory_files` is empty, the `${skills_section}` / `${memory_section}`
placeholder is removed as well.

## Custom Templates

1. Add a `.md` or `.txt` file under `src/ankaloop/prompts/templates/` (or any directory you
   pass to `PromptManager(templates_dir=...)`).
2. Render it by name: `pm.get_system_prompt(context, template_name="reviewer")`.

## Runtime Prompt Assembly

The rendered template becomes the base system prompt of an agent specification. At runtime,
`ContextBuilder` appends everything else the model needs: project rules from `AGENTS.md`, the
skills summary, persona and memory context, the MCP server directory, and the progressive tool
view, all budgeted against the model's context window.
