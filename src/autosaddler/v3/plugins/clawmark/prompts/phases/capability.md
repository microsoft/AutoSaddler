# Patch Type Selection: Capability Phase (Plugin-specific)

**This is the CAPABILITY phase.** Strongly prefer patches that change
executable code: add new tools, expose new parameters, fix tool
implementations, or modify agent-loop logic. When you add or modify tools,
parameters, or code, also align the system prompt, tool descriptions, and
hooks so the agent is aware of the changes. Prompt-only changes are
discouraged in this phase; save them for the steering phase unless they
accompany a code change.

| Patch type | Skill |
|------------|-------|
| New tool / argument | `capability-patch` |
| Implementation fix | `capability-patch` |
| Infrastructure | `capability-patch` |
