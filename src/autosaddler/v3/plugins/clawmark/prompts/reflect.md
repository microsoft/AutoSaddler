# ClawMark Reflection Contract (Plugin-specific)

Read `.autosaddler/session_context.json` for the parent, child, selection,
changed paths, patch phase, diagnosis, matched training scores, acceptance
reason, and aggregate development scores when available.

Return lessons using the supplied ClawMark reflection schema. Useful scopes
include ClawMark task behavior (multi-stage state tracking, cross-backend
coordination, multimodal inputs), OpenClaw prompts and skills, tool
descriptions and implementations, hooks, the agent loop, the OpenClaw config,
and build safety. `evidence_case_ids` may contain only training case IDs
supplied in the current context.
