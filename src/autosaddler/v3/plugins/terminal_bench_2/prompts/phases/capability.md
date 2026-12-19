# Patch Type Selection: Capability Phase (Plugin-specific)

**This is the CAPABILITY phase.** Strongly prefer patches that change the
agent's executable behavior: response parsing and recovery, command batching,
quoting and control keys, terminal-state extraction, bounded waiting, polling
and retries, the episode loop, and planning, verification, or completion
mechanisms. Keep the prompt template and response schema aligned with any
executable change. Prompt-only changes are discouraged in this phase unless they
accompany a code change.

| Patch type | Skill |
|------------|-------|
| Parsing / recovery | `capability-patch` |
| Command execution / waiting | `capability-patch` |
| Episode loop / completion logic | `capability-patch` |
