## Reflection Under ActiveSaddler (Core)

`task_selection` in `.autosaddler/session_context.json` says how this
iteration's mini-batch was chosen: `sampling_action` is `unseen_draw` (never
executed scenarios) or `arm_pull`, and `pulled_arm_id` names the pulled
failure-pattern arm. For a pull, `.autosaddler/curriculum/pull_history/<pulled_arm_id>.json`
holds every earlier attempt on that arm.

The pattern-extraction session that follows this reflection reads your lessons
when it groups this iteration's failures into patterns. State lessons about the
failure mechanism and the repair approach, not about the sampling decision, and
say when a lesson only holds for the pulled arm's scenarios.
