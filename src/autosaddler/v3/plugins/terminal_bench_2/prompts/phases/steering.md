# Patch Type Selection: Steering Phase (Plugin-specific)

**This is the STEERING phase.** The agent's capabilities are already in
place; now refine how it uses them. Focus on text the agent reads: the prompt
template, the response contract, and conditional guidance on inspecting state,
planning, validating, recovering from errors, waiting for long commands, and
deciding completion. Changing executable behavior is discouraged unless
necessary to support a steering fix.

| Patch type | Skill |
|------------|-------|
| Prompt template rule | `steering-patch` |
| Response contract clarification | `steering-patch` |
| Agent-facing message | `steering-patch` |
