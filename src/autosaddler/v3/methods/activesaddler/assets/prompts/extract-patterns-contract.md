# Pattern Extraction Contract (Core)

The pre-patch training evidence is `.autosaddler/training_evidence_before.json`
and the post-patch training evidence is
`.autosaddler/training_evidence_after.json`. Both use the benchmark's own
evidence format, described in the system context; each case record holds the
agent's trace and the evaluation of every repetition.

Return the result using the supplied output schema.
