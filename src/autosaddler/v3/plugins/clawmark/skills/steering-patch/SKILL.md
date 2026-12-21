---
name: steering-patch
description: "Use when the ClawMark diagnosis calls for agent-facing text changes in OpenClaw: prompt rules, skill or tool descriptions, or hook reminders, without new code."
---

# OpenClaw Steering Patch (Plugin-specific)

A steering patch refines how the OpenClaw agent uses capabilities it already
has. It changes only text the agent reads: prompts, skill and tool
descriptions, and hook reminders. It adds no tools or parameters and changes no
implementation logic.

## Root Causes (Plugin-specific)

| Root cause | Signal in the ClawMark evidence |
|------------|---------------------------------|
| Misleading description | The right tool is used with the wrong arguments or a misread result |
| Missing description detail | The intent is right but a constraint or required field is unknown |
| Behavioral pattern failure | Several tasks share the same mistake, such as skipping a stage's deliverable |
| Missing runtime guidance | The agent forgets a constraint exactly when it calls one tool |

## Patterns (Plugin-specific)

- **Description fix:** correct or complete the text only; leave code and
	parameters unchanged.
- **Prompt rule:** keep rules abstract and conditional ("When X, prefer Y"),
	prefer replacing or merging rules over adding them, and re-read existing
	rules for conflicts. Prompt rules apply to every task; use a hook when the
	guidance concerns one tool.
- **Hook reminder:** match the exact tool, keep the message under two
	sentences, state facts about constraints, and follow the hook format already
	used in the repository.

## Constraints (Plugin-specific)

- No task-specific answers, IDs, lookup tables, or names.
- No new code, tools, or parameters.
- Keep additions concise; persistent text consumes context on every turn.
