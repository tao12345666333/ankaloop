"""Memory guidance and pre-compaction flush for AnkaLoop.

Two-layer memory strategy:

1. **MEMORY_GUIDANCE** (always on, zero cost): injected into every system
   prompt, tells the LLM when to proactively use the memory tool during
   normal conversation — user preferences → upsert_fact, personality →
   write_soul, identity → identify, etc.

2. **Memory review flush** (on-demand): when the conversation reaches a
   durability checkpoint (compaction, periodic review, or session rollover),
   run a focused LLM call with only the memory tool available, asking the
   agent to save durable memories before context is compacted or abandoned.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .tool_execution import ToolExecutor, normalize_tool_calls

logger = logging.getLogger(__name__)

MEMORY_GUIDANCE = """\
<memory_guidance>
You have persistent memory that survives across sessions via the `memory` tool. \
Use it proactively — do not wait for the user to ask.

**When to save:**
- User states a durable preference ("I prefer concise replies", "always use TypeScript") \
→ `memory` action: "write" (append to long-term MEMORY.md) or "upsert_fact"
- User defines your personality or role ("you are a careful pair programmer") \
→ `memory` action: "write_soul"
- User tells you who you are (name, identity, avatar, calling) \
→ `memory` action: "identify" (with content) or "write_identity"
- You discover an important project fact or convention \
→ `memory` action: "append" (to history log) or "upsert_fact"
- User corrects your behavior in a way that should persist \
→ `memory` action: "write" or "upsert_fact"

**When NOT to save:**
- Task progress, completed work, temporary TODO state
- Facts that will be stale in a week (PR numbers, commit SHAs, file counts)
- Procedural workflows (those go in skills, not memory)

**Format:** Write memories as declarative facts, not instructions.
  ✓ "User prefers concise replies"  ✗ "Always respond concisely"
  ✓ "Project uses pytest with xdist"  ✗ "Run tests with pytest -n 4"

**Scope:** Use scope="user" for global preferences, scope="project" for \
project-specific facts. Agent identity and soul are global-only: when the user \
names you, defines who you are, or changes your long-term persona, use \
scope="user" with "identify", "write_identity", or "write_soul" unless they \
explicitly ask you to record a non-persona project fact. Default is "user".

**Searching past context:** When the user references a prior conversation or \
you need cross-session context, use `memory` action: "search" before asking \
the user to repeat themselves.

These persist to disk (SOUL.md, IDENTITY.md, MEMORY.md, memory.db) and are \
loaded automatically in every new session.
</memory_guidance>"""


MEMORY_REVIEW_PROMPT = """\
The conversation has reached a memory review checkpoint (compaction, periodic \
review, or session rollover). Save any durable memories that would otherwise \
be hard to recover later.

Focus on:
1. Has the user revealed things about themselves — their persona, desires, \
preferences, or personal details worth remembering?
2. Has the user expressed expectations about how you should behave, your work \
style, or ways they want you to operate?
3. Has the user defined or updated your identity, name, or soul?
4. Did you discover an important project fact or convention that future \
sessions would benefit from knowing?

If something stands out, save it using the memory tool (action: "write", \
"upsert_fact", "write_soul", "write_identity", or "append").
If nothing is worth saving, reply with exactly "Nothing to save." and stop.

Remember: write memories as declarative facts, not instructions to yourself.\
"""


async def run_memory_review(
    client: Any,
    model: str,
    system_prompt: str,
    conversation_snapshot: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_executor: ToolExecutor,
) -> str:
    """Run a post-turn memory review.

    Makes LLM call(s) with the conversation snapshot and a focused review
    prompt. The agent can use the memory tool to save durable facts.
    Runs a simple tool-calling loop (up to 5 iterations).

    Args:
        client: LLM client with a .chat() method.
        model: Model name (unused if client already has model set).
        system_prompt: The current system prompt (for context).
        conversation_snapshot: Recent conversation messages.
        tools: Available tool specs (must include memory tool).
        tool_executor: Memory-only executor bound to trusted runtime context.

    Returns:
        The review result text (or empty string on failure).
    """
    from .content import strip_images_from_messages

    snapshot = strip_images_from_messages(conversation_snapshot)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        *snapshot,
        {"role": "user", "content": MEMORY_REVIEW_PROMPT},
    ]

    try:
        for _ in range(5):
            async_chat = getattr(client, "achat", None)
            if callable(async_chat):
                resp = await async_chat(messages=messages, tools=tools)
            else:
                resp = await asyncio.to_thread(client.chat, messages=messages, tools=tools)

            if not resp.tool_calls:
                return resp.content or ""

            tool_calls = normalize_tool_calls(resp.tool_calls)
            for tc in tool_calls:
                tool_name = tc.name
                tool_id = tc.id

                # Add assistant message with tool call
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": tool_id,
                                "type": "function",
                                "function": {"name": tool_name, "arguments": tc.raw_arguments},
                            }
                        ],
                    }
                )

                # Execute the tool
                if tc.argument_error:
                    result_text = f"Tool argument error: {tc.argument_error}"
                else:
                    assert tc.arguments is not None
                    try:
                        tool_result = await tool_executor.execute(tool_name, tc.arguments)
                        result_text = tool_result.model_text()
                    except Exception as e:
                        result_text = f"Error: {e}"

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_id,
                        "name": tool_name,
                        "content": result_text,
                    }
                )

            # Loop back to let the LLM process tool results

        # Max iterations reached
        return ""
    except Exception as e:
        logger.debug(f"Memory review failed (non-critical): {e}")
        return ""
