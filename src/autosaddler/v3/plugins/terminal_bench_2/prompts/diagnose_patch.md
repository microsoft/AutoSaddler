# Terminal-Bench 2.0 Mutation Task (Plugin-specific)

Read `.autosaddler/session_context.json` for `patch_phase`, the mutation scope
and the runtime paths, `.autosaddler/training_evidence.json` for Terminal-Bench
task evidence, and the core history manifest. For each failing training task,
start from the verifier output and the exception, then read the episode prompts
and responses and the terminal pane only as far as needed to find the earliest
causal divergence: a malformed or unrecoverable model response, weak planning or
missing state inspection, a wrong command, quoting, keystroke, or wait, stale
terminal state, ineffective recovery after an error, premature or delayed
completion, or a timeout or loop-control defect. Use the task's tests and
reference solution to confirm what success required. Then trace the behavior to
the agent source: prompt construction, response parsing, command dispatch, the
episode loop, retry and wait logic, or the completion decision.

Edit only files inside the mutation scope in the current workspace and make one
coherent, task-agnostic change. Keep the prompt template, response schema, and
agent code consistent with each other. AutoSaddler rejects a candidate whose
Python does not compile or whose `AgentHarness` does not import.

Run the `patch-verification` procedure after mutation. Return `intent`, causal
`diagnosis`, `expected_effect`, and exact repository-relative `changed_paths`.
All fields must agree with the final diff and use the supplied Terminal-Bench 2
output schema.
