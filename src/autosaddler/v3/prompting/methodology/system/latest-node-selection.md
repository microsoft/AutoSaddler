# Selection In This Run: Latest-Node Preparation (Core)

This run prepares each iteration's harness the way V1 AutoSaddler did. Where
the statements above describe an evolution session that picks among accepted
candidates without editing them, the following replaces them.

1. **Sample training cases.** The engine selects the training batch first.
2. **Prepare the working harness.** The iteration starts from the latest
	candidate that reached the training gate, accepted or declined (the seed
	before any). Iterations that ended before the gate, because every task
	already passed or the mutation was rejected, leave no such candidate. From
	the second iteration on, a selection session sees the batch, the history,
	and a read-only copy of every such candidate's harness, and edits the
	workspace freely: it may continue from the latest candidate, revert
	regressions, switch to another candidate's harness, or port changes from
	several candidates at line level. The engine verifies the prepared harness;
	if the session fails, changes nothing, or its change is rejected, the
	latest candidate is used unchanged.
3. The rest of the iteration (measure, diagnose and change, verify, measure
	the child, policy gates, reflection) is as described above, applied to the
	prepared harness.

Consequently, in this run:

- Declined candidates are not dead ends. A declined candidate may be the
	latest candidate an iteration starts from, and any candidate's code may be
	reverted, kept, or ported. Acceptance still decides which candidates are
	ranked for the final choice.
- Composition is not limited to whole files or schema-listed units: the
	selection session edits code directly, within the plugin's mutation scope.
- The **Selection** session prepares the harness by editing it and records
	which candidates it drew on. It does not diagnose the current batch; the
	diagnosis session that follows does.
