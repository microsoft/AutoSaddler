# Fixed-Current Preparation (Method)

Begin with history-analysis. Prepare the supplied current candidate in its isolated
workspace before this iteration's training evaluation. Do not choose a new base.
Use measured development score and cost (`.autosaddler/pareto/archive.json`),
archive membership, lessons, source references, and recorded diffs to identify an
evidence-backed local preparation.

Read `.autosaddler/session_context.json`. `fixed_current_candidate_id` is the only
permitted base; `donor_candidate_ids` lists the other archive members you may use
as references.

Choose one of three actions: keep the candidate unchanged; repair inherited quality
loss or cost growth without a compensating gain; or transfer a localized mechanism
from an archive donor. Preserve existing improvements and explain the mechanism and
measured evidence. Do not copy an entire donor file or workspace, add unrelated
features, or invent a new diagnosis without this iteration's execution evidence.

Stage only the necessary edits in the current workspace. Donors do not become
lineage parents. Never reselect the parent, check out or reset a donor, commit, or
cherry-pick. Preserve required work, task validation, and benchmark isolation.
Development cases, their payloads and traces are not preparation evidence; use the
supplied development aggregates only.

Validate the resulting edit. Return the output contract of this session:
`parent_ids: [fixed_current_candidate_id]`, no component sources, the actual
`changed_paths`, the archive donors actually used in `donor_candidate_ids`, and an
evidence-backed `rationale`. Keeping the candidate unchanged is a successful
preparation with empty changed paths and donors. The engine records and finalizes
changed content and measures that exact prepared content on the training batch.
Preparation does not promote a candidate, update the archive, or replace current.
