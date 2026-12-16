## ParetoSaddler Diagnosis (Method)

Diagnose failures or avoidable task-agent cost. Consider both low-quality cases
with improvement headroom and expensive runs with savings headroom, even if every
case in the batch passes. `.autosaddler/pareto/training_costs.json` gives the
priced task-agent cost of each training case and repetition; compare it with the
score and the trace of the same run.

Inspect redundant calls, repeated exploration, oversized context, unnecessary
output, retries and stalls. An expensive run may contain necessary work; a cheaper
run may have skipped required behavior. Compare cheap and expensive, high- and
low-score runs of the same case across repetitions, and identify what the cheap,
correct run did differently. Token or call counts alone do not establish value.

Apply the change to the fixed current candidate. State the expected effects on both
quality and cost, the trade-offs, and the regression risks. A Bayesian bootstrap
screen promotes the change when its joint support for promising movement (more
accurate or cheaper) within the accuracy-loss bound reaches the threshold; the
archive decision happens during development evaluation.
