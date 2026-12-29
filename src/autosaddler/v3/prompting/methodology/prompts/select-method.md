# Candidate Selection And Preparation Method (Core)

Prepare the best possible base harness for this iteration's patch. The
objective is to maximize performance across the task distribution, with the
development score as the proxy. The workspace starts as a copy of the latest
candidate (`latest_candidate_id` in `.autosaddler/session_context.json`).
The diagnosis session that follows patches exactly what you leave here, and
only for the current batch; it will not fix earlier regressions.

Your selection must be data-driven: development scores, regression analysis,
and cross-candidate code comparison, not attachment to accumulated patches.
**Anti-sunk-cost principle:** the number of iterations invested in a lineage
is not a reason to continue it. A long lineage with declining development
scores is a signal to switch, not to persist. Judge each candidate by its
measured performance and the quality of its code.

## Inputs (Core)

- `.autosaddler/session_context.json`: `candidates` lists the seed and every
	candidate that reached the training gate, in iteration order, with its
	status (`seed`, `accepted`, `declined`), training scores before and after
	its patch, development score (only for accepted candidates; `null` means
	not measured), changed units, and `harness_root`, a read-only directory
	holding that candidate's complete harness. `train_case_ids` is the current
	training batch.
- `.autosaddler/history/`: the optimization history (candidate details and
	diffs, iteration outcomes, lessons, and history relevant to the batch).

## 1. Analyze History (Core)

Begin with the `history-analysis` skill. Read the complete history; do not
truncate it. Classify every patch so the classification drives the decision:

- **Patches to revert** (caused regressions): the iteration, candidate, and
	diff that introduced each regression; how severe it was (how many tasks
	regressed, whether the development score dropped); whether it is still
	present in the latest candidate; and the files it touched.
- **Patches to preserve** (drove gains): which produced the largest
	development gains, which fixed tasks that stayed fixed, which generalized
	beyond their batch, and which files and patterns they involve.

## 2. Investigate Candidates (Core)

Weigh development scores, regression history, score trajectory, and code
quality together. Development scores are noisy: small differences may be
evaluation variance, so corroborate them with regression counts and code
inspection. Candidates without a development score were not accepted on
their training batch; use their diffs, measured training outcomes, and code
to assess them.

For the top two or three candidates by development score, compare their
harnesses directly (for example `diff -r` between their `harness_root`
directories) to find divergent files and porting opportunities that scores
alone do not reveal, then read the divergent files to judge which version is
better.

## 3. Choose And Prepare (Core)

- **Continue from the latest candidate** when its lineage is near its peak and
	stable. Revert every identified regression in this session: locate the diff
	that caused it, compare with the pre-regression code, and revert only the
	harmful lines, keeping beneficial changes from the same patch.
- **Switch to another candidate** when the latest candidate's development
	score has dropped well below the best candidate's and the trajectory is not
	recovering: replace the mutable files with that candidate's versions, then
	port verified good changes from the old lineage.
- **Combine candidates** when different candidates have complementary
	strengths in non-overlapping areas.

When porting a change, prefer diff-level precision over copying whole files:
read the change in the history diff, compare the file in the source
candidate's `harness_root` with the workspace, and apply only the lines that
make up the change. Whole-file copies bring unintended changes.

Edit only the plugin's mutation scope. The candidate copies under
`harness_root` are read-only references; never edit them.

## 4. Verify (Core)

If you changed the workspace, run the verification skill's full procedure
before finishing. A broken base harness makes every later step of the
iteration fail. If you leave the workspace unchanged, the latest candidate is
used as is.

## 5. Record The Selection (Core)

Return the structured result: `parent_candidate_ids` lists every candidate
you drew on, whether you continued from it, switched to it, ported lines
from it, or used its code as a reference for a re-implementation (include
the latest candidate when you kept its code), and `reasoning` says what you
took from each and why, including the regressions you reverted.
