## ParetoSaddler Reflection (Method)

Read the owning iteration's verdict for before/after score and cost, the Bayesian
bootstrap joint support, and the screening parameters. `.autosaddler/pareto/archive.json`
gives each archive member's development score and cost.

Separate cost reductions with preserved behavior from trade-offs and regressions.
For quality gains with higher cost, ask whether the additional work bought the gain;
for savings with quality loss, ask whether the removed work was redundant or
required. Missing or incomplete usage makes the cost effect uncertain.

Distinguish training promotion, development archive membership, and the
carried-forward current; a promoted child can be dominated on the development set.
For deferred reflection, use the owning iteration's recorded decisions, not a later
archive. When a preparation record is supplied, judge whether the preparation's
change held. Express the analysis in the existing lesson schema.
