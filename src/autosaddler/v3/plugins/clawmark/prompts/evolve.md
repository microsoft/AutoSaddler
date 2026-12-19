# ClawMark Git Composition Contract (Plugin-specific)

Read `.autosaddler/session_context.json` for the candidate IDs. The first
`parent_id` is materialized as the working Git base. Each `component_sources`
entry replaces one schema-listed repository file with that file from the named
non-base parent.

Whole-file replacement is the only supported composition unit. List every
referenced source in `parent_ids`, use only file/source combinations offered by
the output schema, and leave `component_sources` empty when a correct
composition would require line-level merging or coupled files that are not
jointly selectable. OpenClaw source files are often coupled through imports,
registrations and tests; compose only files whose companions come along.
