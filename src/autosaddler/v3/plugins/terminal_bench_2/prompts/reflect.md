# Terminal-Bench 2.0 Reflection Contract (Plugin-specific)

Read `.autosaddler/session_context.json` for the parent, child, selection,
changed paths, patch phase, diagnosis, matched training scores, acceptance
reason, and aggregate development scores when available.

Return lessons using the supplied Terminal-Bench 2 reflection schema. Useful
scopes include Terminal-Bench task behavior (state inspection, long-running
commands, verification before completion), the prompt template and response
contract, response parsing and recovery, command execution and waiting, the
episode loop and context summarization, and completion decisions.
`evidence_case_ids` may contain only training case IDs supplied in the current
context.
