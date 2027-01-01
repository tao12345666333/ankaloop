## Design Documents

This directory contains internal design documents from AMCP's development phases and feature specifications. These are **not user-facing documentation** — they document the design rationale and implementation plans behind each feature.

> **Historical note:** these documents were written during the project's AMCP era and are kept for
> design context. Names, commands, module paths, and configuration keys in them (such as AMCP,
> `amcp`, `src/amcp/`, and files that have since been renamed or removed) reflect the state at the
> time of writing and may no longer match the current codebase. For current documentation, see the
> [top-level docs directory](../) and the [main README](../../README.md).

### Phase Design Docs

| File | Topic |
|------|-------|
| `phase2-agent-capabilities.md` | Multi-agent architecture (primary/subagent) |
| `phase3-extensibility.md` | Skills, hooks, and slash commands |
| `phase4-smart-compaction.md` | Context compaction strategies |
| `phase5-dynamic-model-database.md` | Model metadata database |
| `phase6-agents-md-support.md` | AGENTS.md project rules |
| `phase7-telegram-integration.md` | Telegram bot integration |
| `phase8-heartbeat-cron.md` | Scheduled tasks and cron |
| `phase9-progressive-view.md` | Progressive context loading |
| `phase10-telegram-first-assistant.md` | Telegram-first assistant experience |
| `phase10-anchor.md` | Execution anchor points for observability |
| `phase11-tracing.md` | OpenTelemetry tracing for turns, LLM calls, tools, subagents |

### Feature Specs

| File | Topic |
|------|-------|
| `kiro-ctrl-d-quit/` | Ctrl+D (EOF) handling in interactive mode |

---

For user-facing guides, see the [top-level docs directory](../) or the [main README](../../README.md).
