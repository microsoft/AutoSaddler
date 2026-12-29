# ClawMark Mutation Task (Plugin-specific)

Read `.autosaddler/session_context.json` for `patch_phase`, the mutation scope
and the build command, `.autosaddler/training_evidence.json` for ClawMark task
evidence, and the core history manifest. For each failing or partial training
task, compare the failed rubric checkers with the agent transcript and the
model-call trace, and locate the OpenClaw prompt, skill, tool, hook, config, or
agent-loop behavior that caused the failure.

Edit only files inside the mutation scope in the current workspace and make one
coherent change. Keep agent-facing text (system prompt, skill and tool
descriptions, hooks) consistent with any executable change. Keep the build
green: AutoSaddler rejects a candidate whose source does not build.

Run the `patch-verification` procedure after mutation. Return `intent`, causal
`diagnosis`, `expected_effect`, and exact repository-relative `changed_paths`.
All fields must agree with the final diff and use the supplied ClawMark output
schema.
