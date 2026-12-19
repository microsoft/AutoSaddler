---
name: capability-patch
description: "Use when the ClawMark diagnosis calls for executable OpenClaw changes: new tools or parameters, implementation fixes, agent-loop logic, or infrastructure limits."
---

# OpenClaw Capability Patch (Plugin-specific)

A capability patch expands what the OpenClaw agent can do by changing
executable code: tools, parameters, implementations, the agent loop, or
infrastructure. A steering patch only changes text the agent reads.

## Root Causes (Plugin-specific)

| Root cause | Signal in the ClawMark evidence |
|------------|---------------------------------|
| Missing capability | No tool supports the required action; the agent improvises, loops, or gives up |
| Tool bug | A tool returns wrong, empty, or truncated results, or crashes on edge cases |
| Insufficient parameters | The agent fetches everything and filters in its reasoning, or passes unsupported values |
| Missing agent-loop logic | The agent runs out of turns without wrapping up, or starts without awareness of the environment |
| Infrastructure limit | Context, timeout, attachment, or configuration limits block a task |

## Applying The Patch (Plugin-specific)

1. Use the history bundle first: build on changes that generalized to the
	development set, avoid recorded bad patterns, and do not repeat an
	approach that already failed on the same tasks.
2. Follow OpenClaw's existing registration and module conventions for tools,
	hooks, commands, and providers. Use `grep` to find every caller of a shared
	function before changing it.
3. Add new parameters with backward-compatible defaults, and confirm the bug
	in the implementation, not only in the transcript.
4. Align agent-facing text with the change. When you add or modify tools,
	parameters, or loop behavior, update the system prompt, skill and tool
	descriptions, and hooks so the agent uses the new behavior; remove any
	conflicting rule.
5. Assess the impact on tasks that currently pass, and keep the change
	reversible and general-purpose.

## Constraints (Plugin-specific)

- No task-specific answers, IDs, lookup tables, or scenario-specific logic.
- No changes to protected paths, ClawMark tasks, or the evaluation model.
- The source must still build; run `patch-verification` before returning.
