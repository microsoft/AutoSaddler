---
name: steering-patch
description: "Use when the Terminal-Bench diagnosis calls for agent-facing text changes to the Terminus-2 agent: prompt template rules, the response contract, or agent messages, without new executable behavior."
---

# Terminus-2 Steering Patch (Plugin-specific)

A steering patch refines how the agent uses capabilities it already has. It
changes only text the agent reads: the prompt template, the response contract,
and agent-facing messages such as the completion confirmation.

## Appropriate Changes (Plugin-specific)

| Root cause | Signal in the Terminal-Bench evidence |
|------------|---------------------------------------|
| Unclear response contract | Valid-looking but wrong `commands` objects, missing durations, misuse of `task_complete` |
| Missing inspection habit | The agent edits or runs before looking at the current state |
| Missing validation habit | The agent declares completion without testing its result |
| Weak recovery guidance | After an error the agent repeats the same command or abandons the plan |
| Misjudged waiting | The agent interrupts long commands or waits far too long |

## Patterns (Plugin-specific)

- Clarify the JSON response contract and the semantics of command objects.
- Add concise conditional guidance ("When X, prefer Y") on inspecting state,
	planning, validating, recovering, waiting for long commands, and deciding
	completion.
- Replace or merge conflicting or redundant rules instead of appending text;
	every rule applies to every task and consumes context on every episode.
- Prefer conditional guidance over absolute prohibitions that could suppress
	valid behavior on unseen tasks.

## Constraints (Plugin-specific)

- Text only: do not change executable behavior in this phase.
- Keep every rule task-agnostic: no task IDs, task wording, expected outputs,
	passwords, reference commands, or verifier-specific conditions.
- Preserve `{instruction}` and `{terminal_state}`, escape literal braces as
	`{{` and `}}`, and keep JSON examples valid.
