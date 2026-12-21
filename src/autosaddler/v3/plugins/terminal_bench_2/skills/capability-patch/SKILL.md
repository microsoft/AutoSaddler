---
name: capability-patch
description: "Use when the Terminal-Bench diagnosis calls for executable changes to the Terminus-2 agent: parsing and recovery, command execution, waiting and retries, the episode loop, or completion logic."
---

# Terminus-2 Capability Patch (Plugin-specific)

A capability patch expands what the agent can do by changing executable code
under `agents/`. A steering patch only changes text the agent reads.

## Appropriate Changes (Plugin-specific)

| Root cause | Signal in the Terminal-Bench evidence |
|------------|---------------------------------------|
| Unrecoverable model response | Parse errors, empty or malformed `commands`, the loop stalls on one bad reply |
| Command execution defect | Quoting, newline, or control-key mistakes; commands typed into the wrong state |
| Stale or truncated observation | The agent acts on old terminal output or misses the part that matters |
| Missing waiting or polling | Long builds or downloads are interrupted or never checked again |
| Loop-control defect | Timeouts with no progress, repeated identical episodes, premature or missing completion |
| Missing general mechanism | No planning, verification, or recovery step where tasks need one |

## Applying The Patch (Plugin-specific)

1. Use the history bundle first: build on changes that generalized to the
	development set, avoid recorded bad patterns, and do not repeat an
	approach that already failed on the same tasks.
2. Read the overridden `Terminus2` methods in the installed source
	(`runtime.terminus2_source`) before changing them; call `super()` where
	the base behavior must be kept, and keep the constructor compatible.
3. Implement the change in a `Terminus2` subclass under `agents/` that still
	exports `AgentHarness` (extend `baseline_terminus2.py`, or create
	`agents/gepa_terminus2.py`).
4. Keep agent-facing prompts and the response schema aligned with the new
	behavior, and remove any conflicting rule.
5. Bound every loop, wait, retry, and retained terminal context, and keep the
	change reversible and general-purpose.

## Constraints (Plugin-specific)

- Modify only the writable `agents/` and `prompt-templates/` paths.
- Do not edit Harbor, benchmark tasks, tests, verifiers, environments, or the
	evaluation configuration.
- No task-specific branches, identifiers, expected values, solution commands,
	benchmark detection, reward manipulation, or verifier bypasses.
- Run `patch-verification` before returning.
