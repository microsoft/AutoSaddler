## ParetoSaddler Objectives (Method)

This run optimizes two objectives at once: task quality (the evaluator score) and
task-agent cost (the USD price of the task agent's recorded model usage, from the
method's pricing). Higher quality and lower cost are both improvements.

The engine keeps an archive of nondominated candidates measured on the development
set. Its newest member is the current candidate, and every iteration starts from it.
Do not select or compose another parent, replace the base, or copy another
candidate's whole workspace. Other archive members are evidence for localized
changes, not permission to transplant a donor workspace.

Training acceptance means promotion to development evaluation, not guaranteed
archive membership or becoming current: a promoted child can be dominated on the
development set. Cost is already priced in `.autosaddler/pareto/`; do not reprice
tokens or add optimizer, judge, or retry accounting to the objective.
