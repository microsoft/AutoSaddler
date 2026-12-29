# Running AutoSaddler V3

V3 is the next version of the optimization engine. It is on `main` next to V2, which it has not replaced yet. It keeps
V2's config layout, durable event store and resume rules, and splits AutoSaddler into a **method** (the
optimization recipe) and **scenario plugins** (one per harness and benchmark pair). This guide shows how to run
V3 locally and on each benchmark that has a V3 plugin.

## Quick start

The credential-free template runs the AutoSaddler recipe against the deterministic fake scenario:

```bash
uv run python -m autosaddler.v3.cli \
  --config configs/v3/local_template.yaml \
  --run-id local-template
```

It prints the method, the selected candidate and its development score. Run the same command again to
resume the run.

## Configuration

Every V3 config starts with `schema_version: autosaddler/v3`. It has the same sections as a V2 config, plus
`method`:

| Section | Responsibility |
|---|---|
| `method` | The optimization recipe (`type: autosaddler`, `activesaddler` or `paretosaddler`; see [ActiveSaddler](#activesaddler) and [ParetoSaddler](#paretosaddler-quality-and-cost)) and its `settings` |
| `scenario` | Plugin type and its settings: sources, datasets, evaluator and mutable harness surface |
| `optimization` | Task selection, objective, gate, development evaluation, final selection, budget, session retries and timeouts |
| `provider` | Optimizer provider (`claude`, `copilot`, `codex` or `fake`), capabilities and settings |
| `storage` | Durable run root; a relative `run_root` is resolved against the config file |

### Objective, gate and final selection

Three `optimization` entries decide what counts as better and what the run keeps:

| Entry | Question | AutoSaddler default |
|---|---|---|
| `objective` (optional) | What "better" means | `{type: score}`: a higher score is better |
| `gate` | Is an iteration's change kept? It compares the working harness and the change on the training batch | `{type: strict_improvement}`: the mean score over the matched valid observations must be strictly higher |
| `final_selection` | Which candidate does the run return? It chooses among the development-evaluated candidates | `{type: best_on_development}`: the highest mean development score; `settings.tie_break` is `latest` (default) or `earliest` |

```yaml
optimization:
  gate:
    type: strict_improvement
  development:
    type: full_on_accept
  final_selection:
    type: best_on_development
    settings: {tie_break: latest}
```

Each gate and final selection supports specific objectives, and each method accepts specific gates and final
selections. A combination that does not fit is rejected before the run starts. V2 configs named the gate
`acceptance` (`matched_valid_strict_improvement`) and the final selection `ranking` (`mean_development_score`, or
`mean_development_score_earliest` for the earliest tie break). A V3 config that still uses those keys is rejected
with the replacement in the error message.

Configuration is strict and fail-closed. Unknown keys are rejected, and so are settings that do not match the
scenario (for example a missing dataset file or a revision that is not a full commit). A run ID can be resumed
only when every resolved input is byte-identical.

Scenario plugins available in V3:

| Plugin | Harness | Benchmark | Example config |
|---|---|---|---|
| `fake` | Structured component map | Synthetic cases | `configs/v3/local_template.yaml` |
| `meta_are` | Meta-ARE default ReAct agent (Git) | GAIA2 | `configs/v3/meta_are_smoke.yaml` |
| `clawmark` | OpenClaw source (Git) | ClawMark | `configs/v3/clawmark_smoke.yaml` |
| `terminal_bench_2` | Terminus-2 agent project (Git) | Terminal-Bench 2.0 | `configs/v3/terminal_bench_2_smoke.yaml` |

### Options that reproduce the pre-V3 (V1) engine

Five opt-in settings make a V3 run behave like the engine used for the paper's experiments. Leave them out to
use V2 behaviour.

| Setting | Value | Effect |
|---|---|---|
| `method.settings.parent_selection` | `latest_node` | Each iteration samples its training tasks first. A selection session that sees the batch then prepares the working harness by editing the latest candidate that reached the training gate, whether accepted or declined (V1's Session 0). The default, `accepted_pool`, lets an evolution session choose among accepted candidates without seeing the batch. Only scenarios with a `select` session support `latest_node`; currently that is `terminal_bench_2`. Other scenarios are rejected before the run starts. |
| `optimization.task_selection.type` | `v1_epoch_shuffled` | V1's mini-batch sampler, which gives the same batch sequence for the same seed. The number of training tasks must be a multiple of `batch_size`. |
| `optimization.final_selection.settings.tie_break` | `earliest` | Breaks ties in mean development score in favour of the earliest candidate, as V1 did. The default, `latest`, breaks them in favour of the latest. |
| `optimization.budget.rollout_scope` | `development` | Counts only development-set rollouts toward `max_rollouts`, as V1's metric-call budget did. The default, `all`, counts every evaluation attempt. |
| `provider.settings.tools` (Copilot) | `extended` | The pre-V3 Terminal-Bench 2 tool allowlist, which names the tools of both model families: `rg` and `apply_patch` for GPT models, `grep`, `edit` and `create` for Claude models, plus `read_bash`/`stop_bash`/`list_bash` and `web_fetch`. The default, `base`, is V2's list (`view`, `glob`, `grep`, `edit`, `bash`, `skill`, `web`); with it GPT models have no editing tool and edit files through `bash`. |

## ParetoSaddler (quality and cost)

`method.type: paretosaddler` optimizes two objectives at once: task quality (the evaluator score) and the
task agent's cost in USD. It keeps an **archive** of development-evaluated candidates that no other candidate
dominates on (mean development score, mean task-agent cost). The newest archive member is the **current**
candidate, and every iteration starts from it. `configs/v3/meta_are_paretosaddler_smoke.yaml` is a bounded
GAIA2 example and `configs/v3/meta_are_paretosaddler_full.yaml` mirrors the research branch's full GAIA2 run;
prepare and run them as in the [GAIA2 section](#gaia2-meta-are). Both pin the Meta-ARE revision that reports
cached input tokens and use the research branch's mutation scope (`are/simulation/apps` instead of only its
`agent_user_interface.py`). That scope is for ParetoSaddler runs only: a Meta-ARE config of another method that uses
it is rejected.

Install the optional numpy dependency, which the screen uses:

```bash
uv sync --extra pareto
```

Each iteration runs, in this order:

1. **Archive current.** The working harness is the archive's current member; no session chooses it.
2. **Training batch.** The configured task selection samples the batch.
3. **Preparation** (from the second iteration). A `prepare` session may edit the current candidate before it is
   measured, using the batch's evidence and the other archive members as donors (it may cite only eligible
   members). If it changes nothing, or fails without changing its workspace, the current candidate is used
   unchanged. If its change is rejected, or a failed attempt had already changed its workspace (which is then
   not retried), the iteration ends with the current candidate.
4. **Training run.** The working harness runs the batch. The iteration continues even when every task
   succeeds, because a cheaper harness is also an improvement.
5. **Diagnosis and patch.** The benchmark's diagnosis session, rendered with the ParetoSaddler methodology
   (see **Prompts** below).
6. **Screen.** The child runs the same batch. A Bayesian bootstrap promotes it when its joint support for
   being *promising* (more accurate or cheaper) and *safe* (losing at most `max_accuracy_drop` accuracy)
   reaches `joint_support_threshold`.
7. **Development and archive.** A promoted child is evaluated on the development set (a candidate is evaluated
   there at most once) and the archive is recomputed. A promoted child can still be dominated; the iteration
   carries forward the archive's current member.

ParetoSaddler is configured by its objective, gate and final selection under `optimization`. They support only
the `score_and_cost` objective, and the method accepts only them; `method.settings` takes no keys:

```yaml
optimization:
  objective:
    type: score_and_cost
    settings:
      pricing: {input_usd_per_million: 5.0, cached_input_usd_per_million: 0.5, output_usd_per_million: 30.0}
  gate:
    type: pareto_screen
    settings: {draws: 10000, rng_seed: 42, max_accuracy_drop: 0.10, joint_support_threshold: 0.70}
  development:
    type: full_on_accept
  final_selection:
    type: pareto
    settings: {mode: pareto}
```

| Setting | Default | Meaning |
|---|---|---|
| `objective.settings.pricing` | required | `input_usd_per_million`, `cached_input_usd_per_million` and `output_usd_per_million` for the task model; each a finite nonnegative number, and at least one positive |
| `gate.settings.draws` | `10000` | Bootstrap draws per arm |
| `gate.settings.rng_seed` | `42` | Seed of the bootstrap's random numbers |
| `gate.settings.max_accuracy_drop` | `0.10` | Largest accuracy loss a promoted child may have |
| `gate.settings.joint_support_threshold` | `0.70` | Joint support needed to promote |
| `final_selection.settings.mode` | `score` | `score` (best development score in the archive), `cost` (lowest cost) or `pareto` (the current member); ties go to the newest member |

`optimization.development` must be `full_on_accept`. The `prepare` session uses
`optimization.selection_timeout_seconds`. Use at least two `scenario.settings.repetitions`: with one, the
bootstrap has no repetition noise to sample.

**Cost.** An observation's cost is the model usage that the task agent recorded for the attempt that produced
it, priced with the objective's `pricing`. Judge usage and optimizer sessions are not part of the objective. As in the research
branch, an observation has a price only when its attempt recorded at least one task-agent call and every call is
complete: the plugin reported its prompt, completion and cached-input token counts (`usage_incomplete` is
false). An observation without a positive price stops the run: right after the working harness's batch run
(before the diagnosis session), at the screen for the child's batch run, or at the archive update for a development
evaluation; it is never priced as zero or as all-uncached input. Only scenarios that record task-agent usage can run ParetoSaddler:
`meta_are`, `terminal_bench_2`, and `clawmark` when model routing is configured. Others, and a missing numpy,
are rejected before the run starts. `terminal_bench_2` and `clawmark` currently record a missing cached-input
count as 0 and do not mark their usage incomplete, so with them the rule cannot tell a missing count from zero
cached tokens.

With `meta_are`, also set `scenario.settings.timeout_without_complete_usage: execution_error` (the example configs
do). A scenario timeout whose task-agent usage is missing or incomplete then counts as an execution error, which
the infrastructure retries rerun, instead of a scored failure without a price. The setting is optional and
defaults to `task_failure`, the behaviour of other methods.

**Results.** `result.json` and the `RunCompleted` event record `current_candidate_id`, `archive_candidate_ids`
and `archive` (each member's development score, cost and evaluation ID) in addition to the selected candidate.
The archive is recorded after every development evaluation as an `ExtensionStateChanged` event with namespace
`autosaddler.pareto.archive`; each preparation is recorded with namespace `autosaddler.preparation`. As in the
research branch, each `IterationStarted` records the iteration's `working_candidate_id` (the archive's current
member), `snapshot.json` has a `pareto` entry (`archive_candidate_ids`, `current_candidate_id`), and
`evolution_dag.json` gives screened children the status `promoted` or `declined`, development-evaluated
candidates their `development_aggregate`, `development_cost` and `development_evaluation_id` and the status
`archived` or `dominated`, the current member the status `current` (the selected candidate `selected`), and lists
`archive_candidate_ids`, `current_candidate_id` and `selected_candidate_id`. Runs of other methods record none of
these.

**Resuming.** An iteration that started before an interruption is finished when the run resumes, even if the
budget is spent by then (its own rollouts count toward the budget), as in the research branch. Other methods
check the budget again before a resumed iteration.

**Prompts and Meta-ARE behaviour.** A scenario plugin can supply a ParetoSaddler variant of its components
through the method variant, the one way a plugin gives a method benchmark-specific behaviour (see
[ActiveSaddler's prompts](#prompts)). The method selects it when the run is built, passing its records as a
`ParetoSupport` (`autosaddler.v3.prompting.pareto`); runs of other methods never see it. The Meta-ARE plugin's
variant restores the research branch's behaviour:

- *Prompts.* The ParetoSaddler methodology (`src/autosaddler/v3/methods/paretosaddler/methodology/`: system
  invariants, method prompts, history-analysis and causal-diagnosis skills) replaces the shared methodology, and
  the plugin's Pareto prompts (`plugins/meta_are/pareto/prompts/`) replace its `evolve` prompt and are appended to
  its `diagnose_patch` and `reflect` prompts. Preparation gets the history-analysis, phase patch (`capability-patch` or
  `steering-patch`) and patch-verification skills, the phase as its mutation label, and an output schema whose
  `donor_candidate_ids` enumerates the eligible archive members. The texts are the research branch's, except
  that the invariants list "use the fixed current" before "sample training cases" (every V3 method chooses the
  working harness before sampling the batch).
- *Evidence and history.* Training evidence adds each repetition's `cost` and `model_usage`, each case's
  `observed_repetitions` and the `requested_repetitions`. The history bundle adds the archive state
  as top-level fields (`objective_mode`, `repetitions`, `archive_candidate_ids` and `current_candidate_id`), each
  candidate's development cost and Pareto status (`current`, `archive`, `promoted`,
  `dominated`, `selected`) and each iteration's working candidate and preparation.
- *Evaluation.* An invalid run is retried alone (one case, one repetition, one worker) instead of rerunning the
  case's whole batch, and the task agent's usage summary includes cached input tokens.

`tests/v3/regression/test_v3_paretosaddler_sessions_match_research.py` checks that V3 renders every
ParetoSaddler session on Meta-ARE (system context, prompt, skills, schema and workspace files), sends the same
benchmark requests, and records the same iteration starts, projections and resumption after an interruption as
the research branch, from fixtures recorded by running the research branch
(`record_paretosaddler_sessions.py`); the test lists the only allowed differences.

Benchmarks without a variant (`terminal_bench_2`, `clawmark`) get a generic V3 fallback, the method's prompt
overlay, for which the research branch had no equivalent: ParetoSaddler guidance appended to their `diagnose_patch` and `reflect` prompts, a
`prepare` session built from their `evolve` session, and `.autosaddler/pareto/archive.json`,
`.autosaddler/pareto/prompt_overlay.json` and (for diagnosis) `.autosaddler/pareto/training_costs.json` in the
workspace.

### Differences from the research branch

ParetoSaddler was first built on the V2 engine (`feat/paretosaddler`). The V3 recipe makes the same decisions on
the recorded scenarios in `tests/v3/regression/golden_paretosaddler/`, including every bootstrap joint support.
It differs by design in these ways:

| Research branch (V2) | V3 recipe |
|---|---|
| The Meta-ARE plugin priced `cost.currency_amount` from its own `task_agent_pricing` | The method prices recorded task-agent usage with the `score_and_cost` objective's `pricing`, for any plugin that records usage; the completeness rule is the same |
| With pricing configured, Meta-ARE turned an unpriced scenario timeout into an execution error | The same rule is the opt-in Meta-ARE setting `timeout_without_complete_usage: execution_error` |
| Any `task_agent_pricing` with the three rates was accepted; with every rate zero the run failed after the seed's development evaluation, when no observation had a positive cost | Pricing must have finite nonnegative rates with at least one positive; all-zero pricing is rejected when the configuration is built |
| Preparation ran as an `evolve` session | Preparation is its own `prepare` session kind, with the selection timeout |
| Meta-ARE's Pareto methodology was shared (`prompting/methodology/pareto`) | It belongs to the method (`methods/paretosaddler/methodology`); its texts are the same except that the system invariants put "use the fixed current" before "sample training cases" |
| A `ParetoArchiveUpdated` event | An `ExtensionStateChanged` event (namespace `autosaddler.pareto.archive`) |
| `final_selection: pareto` selected no single candidate | `final_selection` mode `pareto` selects the current member (so `evolution_dag.json` marks it `selected` rather than `current`); the archive is recorded either way |
| Pareto mode was detected from the acceptance policy or from Pareto events, and some changes (single-key retries, the evidence cost fields, cached input in the usage summary, rejecting a failed preparation that changed its workspace, the wider Meta-ARE mutation scope) applied to every run | The method is chosen by `method.type`, and its objective, gate and final selection are named in `optimization`; all of the research branch's Pareto behaviour applies only to ParetoSaddler runs, through the recipe and the plugin's variant (the Meta-ARE mutation scope `are/simulation/apps` is rejected for other methods) |
| `Cost` records gained `cached_input_tokens` and `uncached_input_tokens` (for every method; set only on Meta-ARE observations the plugin priced) | `Cost` is unchanged; the split is kept in the task agent's usage records and in ParetoSaddler's training evidence |
| A candidate finalized again (for example a preparation that reproduced a declined child) replaced its node in `evolution_dag.json`, dropping its iteration and development aggregate, and one that reached the gate again took that gate's record | The node is kept; at the gate again it keeps its first record unless a later one accepts it (see [run artifacts](#run-artifacts-and-resumption)) |
| A batch run of the working harness with an observation without a positive task-agent cost failed the run at the screen, after the diagnosis session and the child's batch run (an iteration whose diagnosis changed nothing went on) | The run fails right after that batch run, before the diagnosis session; `.autosaddler/pareto/training_costs.json` always lists every observation |
| Meta-ARE single-key retries ran the key with the fewest attempts next, and failed the evaluation only when that key had no attempts left, so the other keys' retries were paid for after one key was already out of attempts | The evaluation fails as soon as any invalid key has no attempts left |
| Any `FileNotFoundError`, `TypeError` or `ValueError` during preparation, including one from the session runner (for example a corrupt recorded session) or the event log, recorded the preparation as rejected and the run went on | Only an error of the preparation's change (its recorded workspace delta, applying it, or building the candidate) rejects the preparation; other errors stop the run |

## Running a benchmark

Every benchmark run follows the same steps:

1. Prepare the harness repository and the benchmark inputs (see the benchmark's section below).
2. Copy the example config and point its paths and model settings at your setup.
3. Export the credentials that the task agent and the optimizer provider need.
4. Run from a working directory **outside** this repository, so the optimizer's generated workspaces cannot
   pick up this repository's agent instructions through Git ancestry. Use a new run ID for every independent run:

```bash
cd ../working_dir
RUN_ID="my-run-$(date -u +%Y%m%dT%H%M%SZ)"
uv run --project ../AutoSaddler \
  python -m autosaddler.v3.cli \
  --config PATH/TO/CONFIG.yaml \
  --run-id "$RUN_ID"
```

### Run artifacts and resumption

A run directory is self-contained. Depending on the scenario it includes:

```text
<run-root>/<run-id>/
├── events.jsonl          # authoritative event log
├── manifest.json         # resolved inputs and their digests
├── resolved_config.yaml
├── resolved/             # resolved sources, recipe, policies, prompts and benchmark
├── snapshot.json
├── evolution_dag.json
├── metrics.jsonl
├── metrics-summary.json
├── result.json           # written when the run completes
├── candidates/
├── evaluations/          # per-task benchmark outputs and traces
├── evidence/             # what each diagnosis session was shown
├── sessions/             # optimizer session transcripts
├── mutation-deltas/      # Git harnesses only
└── workspaces/
```

In `evolution_dag.json`, a candidate whose content is finalized again by a later mutation keeps its node. If it
reaches the gate again, the node keeps its first gate record (status, iteration and development aggregate) unless a
later record accepts it; then it shows that accepting record, since an accepted candidate stays in the accepted pool.

To resume after an interruption, make sure no process is using the run ID, then run the same command with the
same inputs again. Work already recorded in `events.jsonl` is not repeated. Never run two processes against one run ID.
Check `sessions/` and `evaluations/` before you share a run: traces can contain prompts, responses, tool
arguments, local paths and other sensitive data.

To branch a nonterminal checkpoint into a new run:

```bash
uv run python -m autosaddler.v3.cli \
  --config CONFIG.yaml \
  --run-id NEW_RUN_ID \
  --fork-from-run-id SOURCE_RUN_ID \
  --fork-through-sequence LAST_EVENT_SEQUENCE
```

Only `optimization.budget.max_iterations` may differ between the source and the fork.

## ActiveSaddler

ActiveSaddler is AutoSaddler with an agent-driven training curriculum. It groups training failures into
**failure-pattern arms** and decides which training tasks drive each harness update. Every iteration:

1. An evolution session chooses the working harness, as in AutoSaddler.
2. If no arm exists yet, the curriculum draws unseen training tasks. Otherwise a `decide_arm` session chooses
   between pulling a known arm and drawing unseen tasks. For a pull, a `score_arms` session scores every arm
   against the working harness, and one arm is sampled by a softmax over the scores. Its tasks form the batch.
   Once every task has been drawn and every arm has been pulled since, a new draw epoch makes the executed
   tasks that own no arm drawable again.
3. Diagnosis, patching, the gate, the development evaluation and reflection run as in AutoSaddler.
4. After the reflection, an `extract_patterns` session groups the iteration's failures, before and after the
   patch, into new or existing patterns. The arms the batch overlapped record how active their pattern still is.

If no task can be selected, the iteration ends with the outcome `no_selectable_cases`.

### Configuration

```yaml
method:
  type: activesaddler
  settings:
    softmax_temperature: 0.15
    min_prob: 0.0
    ema_eta: 0.9
    pattern_extraction_timeout_seconds: 300
    arm_scoring_timeout_seconds: 300
optimization:
  task_selection:
    type: epoch_shuffled
    batch_size: 2
    seed: 0
```

| Setting | Meaning |
|---|---|
| `softmax_temperature` | Temperature of the softmax over arm scores (> 0) |
| `min_prob` | Probability floor of every arm, in [0, 1) |
| `ema_eta` | Decay of the pattern-activity average shown to the agent; selection does not use it |
| `pattern_extraction_timeout_seconds` | Timeout of `extract_patterns` sessions |
| `arm_scoring_timeout_seconds` | Timeout of `decide_arm` and `score_arms` sessions |
| `failure_rule` | Optional. `mean_score_below_half` (default, as in the research branch): a task failed if its mean score is below 0.5. `any_unsuccessful`: a task failed if any repetition did not succeed. With the default, an iteration whose tasks all have a mean score of at least 0.5 but some unsuccessful repetition is still patched (the all-pass early exit needs every repetition to succeed), yet schedules no `extract_patterns`, so the arms its batch overlapped get no observation for it. This happens with `repetitions` > 1, and also with one repetition on a benchmark with partial scores (ClawMark, Terminal-Bench 2), where a score in [0.5, 1.0) is not a success. `any_unsuccessful` covers that case |
| `reflection_context` | Optional, default `true`. Gives the reflection session the curriculum prompts and a summary of how the batch was chosen (the arm decision and the pulled pattern) |

The five required settings are those of the ActiveSaddler research branch. The method requires
`optimization.task_selection.type: epoch_shuffled` and takes the batch size and seed from it. It uses the
`score` objective, the `strict_improvement` gate and the `best_on_development` final selection; other gates or
final selections are rejected. Session retries and backoff apply to the curriculum sessions as to the others.

### Differences from the research branch

V3's ActiveSaddler behaves as the research branch (`feat/activesaddler`) does, except for these agreed changes:

1. **The working harness is chosen before the batch is sampled, by every method.** ActiveSaddler already did so
   in the research branch; the change is in the shared prompts that every method uses. The optimizer invariants
   list parent selection before sampling, the evolution method and the Meta-ARE evolution prompt no longer refer
   to the current training batch, and the history-analysis skill reads `current_batch.json` only in sessions
   that have a batch.
2. **One default.** `reflection_context` defaults to `true`: the reflection session gets the curriculum system
   context, a short curriculum section, the pattern registry, and in `.autosaddler/session_context.json` the arm
   decision and the pulled arm (its label and cases, as in the batch record). The research branch's reflection
   did not see the curriculum. Set `reflection_context: false` to reproduce the research branch. `failure_rule`
   defaults to the research branch's `mean_score_below_half`; `any_unsuccessful`, the rule the training gate and
   the all-pass early exit use, is optional. The two rules disagree only when repetitions of one task disagree.
3. **ClawMark and Terminal-Bench 2 get generic curriculum contracts.** The research branch had curriculum
   prompts for Meta-ARE only. On other benchmarks the curriculum sessions use benchmark-agnostic response
   contracts and the output schema versions `autosaddler-pattern-extraction/v1`, `autosaddler-arm-decision/v1`
   and `autosaddler-arm-scoring/v1`. On Meta-ARE they use the research branch's Meta-ARE contracts (below).
4. **Bug fix: the history keeps each iteration's facts.** In the research branch, the `extract_patterns` work
   scheduled after a reflection overwrote the iteration's record in `.autosaddler/history/` (its batch, scores,
   diagnosis and parents) with `null`, and the iteration dropped out of `current_batch.json` and the relevant-case
   files. V3 takes an iteration's facts from its reflection only, so later sessions see them.
5. **Bug fix: an abandoned reflection still feeds the curriculum.** When a reflection session failed after all its
   retries, the research branch abandoned it without scheduling `extract_patterns`, so the iteration's failures were
   never grouped into patterns and the arms its batch overlapped got no observation. V3 schedules the extraction as
   after a reflection, with no lessons; if the extraction fails too, the arms are still observed.

`tests/v3/regression/test_v3_activesaddler_matches_research.py` checks that the curriculum makes the research
branch's decisions. `tests/v3/regression/test_v3_activesaddler_prompt_parity.py` checks that every Meta-ARE
session gets what the research branch gave it (prompts, skills, output schema and every workspace file),
allowing only the changes above (for the history fix, only the research branch's `null` values filled in and the
dropped iterations added back).

### Prompts

The curriculum prompts wrap the benchmark plugin's prompt pack:

- Evolution, diagnosis and (with `reflection_context: true`) reflection sessions keep the plugin's prompts. The
  curriculum's system context is added after the plugin's system context, and a short curriculum section after
  its task prompt. Diagnosis and reflection sessions also see the pattern registry under `.autosaddler/curriculum/`
  in their workspace.
- The `decide_arm`, `score_arms` and `extract_patterns` sessions start from the plugin's reflection session, with
  its system context, history files, skills and capabilities. The curriculum replaces the task prompt with its
  method and a response contract, adds its skills (`symptom-extract` and `symptom-normalize` for pattern
  extraction, `progress-scoring` for arm scoring), and sets the output schema. `extract_patterns` also gets the
  training evidence from before and after the patch, as `.autosaddler/training_evidence_before.json` and
  `.autosaddler/training_evidence_after.json`. The plugin reads it and checks its digest and the plugin's evidence
  schema (on Meta-ARE, `autosaddler-meta-are-evidence/v1`), as for diagnosis.

On Meta-ARE, the response contracts and output schema versions are the research branch's. The plugin keeps them
in `plugins/meta_are/curriculum/prompts/` and supplies them through its variant for ActiveSaddler (see below):

| Session | Contract | Output schema version |
|---|---|---|
| `extract_patterns` | Each GAIA2 case record holds the agent trace (per-repetition agent interactions) and the evaluation rationale (per-repetition judge rationale and scores) | `autosaddler-meta-are-pattern-extraction/v1` |
| `decide_arm` | Return the decision using the supplied Meta-ARE arm decision schema | `autosaddler-meta-are-arm-decision/v1` |
| `score_arms` | Return the scores using the supplied Meta-ARE arm scoring schema | `autosaddler-meta-are-arm-scoring/v1` |

Each session's `.autosaddler/prompt_assets.json` lists every prompt asset the session receives, the plugin's and
the curriculum's, in composition order, with the research branch's asset IDs and source names
(`shared/curriculum_methodology/...`, `plugins/meta_are/curriculum/prompts/...`). The run records the curriculum
prompt sources under `resolved/prompts/curriculum/sources/`, lists them in
`resolved/prompts/curriculum/assets.json`, and records the extended compositions in
`resolved/prompts/curriculum/compositions.json`. Runs of other methods do not record the Meta-ARE curriculum
contracts, so their provenance is unchanged. The curriculum's state is recorded in `events.jsonl` and projected to
`strategy/curriculum.json`.

A plugin gives a method benchmark-specific behaviour in one way: a **method variant**. Its components may define
`method_variant(method, support)`, which returns the plugin's own variant of its components for that method, or
nothing. `support` is what the method offers a variant (`Recipe.method_support`), typed by a method-neutral
protocol, so the plugin does not import method code. For ActiveSaddler it is a `CurriculumSupport`
(`autosaddler.v3.prompting.curriculum`): Meta-ARE's variant passes its `CurriculumContract`s and gets back its
prompt pack with the curriculum prompts and the curriculum provenance to record. A plugin without a variant for the
method (ClawMark, Terminal-Bench 2) keeps its components; the same curriculum prompts then wrap its prompt pack as the
method's prompt overlay, with the generic contracts, and record their provenance for it. Either way, a prompt pack
that implements `ComposablePromptPack` (`autosaddler.v3.prompting.overlays`: it reports the prompt assets it composed
a session from and reads its own training evidence) is extended composition by composition; the three benchmark
plugins implement it. With a prompt pack that does not, the curriculum text is appended to the rendered session and
the evidence digest is checked.

### Running on GAIA2

Two GAIA2 configs use ActiveSaddler. Prepare the inputs as for [GAIA2 (Meta-ARE)](#gaia2-meta-are) and run them in
the same way. Both incur provider charges.

- `configs/v3/meta_are_activesaddler_smoke.yaml` is the GAIA2 smoke config with ActiveSaddler. It runs up to
  three iterations and 40 rollouts.
- `configs/v3/meta_are_activesaddler_full.yaml` is the V3 version of the research branch's full run
  (`configs/v2/meta_are_activesaddler_full.yaml`): the full training and validation manifests, batches of three
  tasks with seed 42, 3600-second curriculum sessions, up to 2000 iterations and 30000 rollouts, and the same
  scenario models and optimizer provider. It keeps the defaults for `failure_rule` (the research branch's) and
  `reflection_context` (V3's); a commented line in its `method.settings` gives the research branch's
  `reflection_context`.

Both pin Meta-ARE `dbf3f59`, as `meta_are_smoke.yaml` does, and set the optional Meta-ARE
`capability_transition_mode: full_coverage`. The patch phase then switches from capability to steering once every
training task has been sampled in an earlier iteration, instead of after `capability_phase_iterations`. A
curriculum re-pulls known arms, so an iteration count does not imply that every task was seen. With
`full_coverage`, `capability_phase_iterations` must be `0`. A nonzero `capability_phase_max_iterations` forces the
switch after that many iterations. Both keys are optional, but set both or neither: Meta-ARE rejects a config with
only one of them. A config without them keeps the iteration-count schedule.

## GAIA2 (Meta-ARE)

`configs/v3/meta_are_smoke.yaml` is the V3 version of the V2 GAIA2 smoke config. Its scenario settings are
the same as in V2. It runs seven GAIA2 scenarios (six training cases and one development case) for two
optimization iterations. It is a bounded integration run, not the full paper experiment. It can take several
hours and incurs provider charges.

### 1. Prepare the repositories

Use this sibling layout, which the config's relative paths expect:

```text
<parent>/
|-- AutoSaddler/
|-- Meta-ARE/
|-- meta_are_data/
`-- working_dir/
```

Clone the adapted Meta-ARE repository at the revision pinned by the config. V3 configs pin `dbf3f59`, which adds
per-call cached input token counts to the task agent's usage (ParetoSaddler needs them to price observations).
It is a descendant of `395d1dd`, the revision V2 configs pin, so one clone serves both.

```bash
cd ..
git clone https://github.com/pshlego/Meta-ARE.git Meta-ARE
git -C Meta-ARE checkout --detach dbf3f59cab650a4cc076923bc580b6851e9fb299
mkdir -p working_dir
cd AutoSaddler
uv sync --extra meta-are-setup
```

### 2. Provision the benchmark inputs

Provision the seven manifest-selected GAIA2 payloads from the pinned Hugging Face revision. `HF_TOKEN` is
optional for this public dataset but avoids anonymous rate limits:

```bash
uv run --extra meta-are-setup python scripts/meta_are/provision_gaia2_scenarios.py \
  --destination-root "$PWD/../Meta-ARE/datasets_local/gaia2_smoke" \
  --revision 78ea3bdbdeec2bdcd6afa5420915d8a22f23ed99
```

The command must report `"file_count": 7`. Then provision the demo filesystem (about 260 MB):

```bash
uv run --extra meta-are-setup python scripts/meta_are/provision_demo_filesystem.py \
  --destination-root "$PWD/../meta_are_data/gaia2_filesystem" \
  --revision 132e26376f5e963bb59f64bcccdd02188cb08dee \
  --meta-are-project ../Meta-ARE
```

Both commands are idempotent. They record source revisions and content digests, and they reject mismatched
local files. Evaluation runs with Hugging Face clients forced offline.

### 3. Configure providers and run

The example uses OpenAI `gpt-4.1-mini` for the task agent and the judge, and Anthropic `claude-opus-4-6` for
the optimizer:

```bash
export OPENAI_API_KEY="..."
export ANTHROPIC_API_KEY="..."
cd ../working_dir
RUN_ID="meta-are-smoke-$(date -u +%Y%m%dT%H%M%SZ)"
uv run --project ../AutoSaddler \
  python -m autosaddler.v3.cli \
  --config ../AutoSaddler/configs/v3/meta_are_smoke.yaml \
  --run-id "$RUN_ID"
```

Runs are written under `working_dir/outputs/v3_meta_are/runs/<run-id>/`.

To use other models, change `model`, `model_provider`, `model_wire_api` and `model_endpoint` (task agent)
and `judge_model`, `judge_provider` and `judge_endpoint` (judge) under `scenario.settings`. The `responses`
wire API is accepted only with `model_provider: copilot`. Change the optimizer under `provider`. For example,
a Copilot provider takes `model`, `reasoning_effort`, an optional `tools` (`base`, V2's tool allowlist and the
default, or `extended`; see [the pre-V3 options](#options-that-reproduce-the-pre-v3-v1-engine)) and an optional
custom `provider` block with `type`, `base_url`, `wire_api`, `model_id` and `wire_model`.

Task-agent usage records carry `cached_input_tokens` and `uncached_input_tokens` when Meta-ARE reports a cached
count (revision `dbf3f59` and later). Usage is marked `usage_incomplete` when the run's stats have no prompt or
completion counts, or when a call has no cached-input count (Meta-ARE records `null` for a call whose model provider
reported no cached count; it always records a number for a call's prompt and completion counts, so `null` there is
rejected as malformed). The optional `scenario.settings.timeout_without_complete_usage` decides what a scenario
timeout without complete task-agent usage means: `task_failure` (the default, as in V2) scores it as the task's
failure, and `execution_error` makes it an execution error that the infrastructure retries rerun.

## ClawMark (OpenClaw)

The `clawmark` plugin optimizes OpenClaw's source code and configuration on ClawMark tasks. Each candidate is a
commit of the OpenClaw repository. AutoSaddler builds each candidate once (the build is cached by source
content) and mounts the build read-only into ClawMark's agent container. ClawMark then runs each task in Docker
and grades it with its rubric. A task's score is the weighted fraction of rubric checks passed, and a task
passes only with every check passed.

`configs/v3/clawmark_smoke.yaml` runs three training tasks and three development tasks (the smoke manifests in
`configs/datasets/ClawMark/`) for two optimization iterations. The full splits are described in
`configs/datasets/ClawMark/README.md`.

### 1. Prepare ClawMark

The config expects this sibling layout:

```text
<parent>/
|-- AutoSaddler/
|-- ClawMark/
|-- openclaw/
`-- working_dir/
```

Set up the ClawMark checkout as its own README describes:

1. Run `uv sync` in the checkout. AutoSaddler runs `uv run clawmark` there by default (`clawmark_command`).
2. Create its `.env` with the model credentials and the service credentials that the tasks need (for example
   Notion and Google). ClawMark reads `ANTHROPIC_API_KEY` and `ANTHROPIC_API_BASE` for the agent's model,
   whatever the API format.
3. Build the agent image:

   ```bash
   docker build -t clawmark-main:latest -f docker/Dockerfile docker/
   ```

Each manifest task ID `<domain>_task<N>` must exist as `tasks/<domain>/task<N>/task.py` in the checkout.
AutoSaddler checks this when the run starts.

### 2. Prepare the OpenClaw seed

`source_repo` is a Git checkout of the OpenClaw source that ClawMark runs. The seed commit must contain the
harness configuration that ClawMark passes to OpenClaw, at `config/clawopt-harness.yaml` by default
(`openclaw_config_path`). Commit the seed, then set `base_revision` to its full 40-character SHA.

The host needs Node.js with `corepack` for `build_command`. A patch is rejected before it costs any rollouts if
its build fails, or if `openclaw config validate` in the `clawmark-main:latest` image rejects its harness
configuration (`config_validation_image`). By default the optimizer may edit the whole
repository except `tasks`, `node_modules` and `dist` (`writable_paths` and `forbidden_paths`).

### 3. Configure models and run

`model` and `api_format` select the OpenClaw agent's model. ClawMark receives them as `MODEL` and
`API_FORMAT`. `api_format` is `anthropic`, `openrouter` or `openai-responses`. The example uses an Anthropic
model for the agent and Anthropic `claude-opus-4-6` for the optimizer:

```bash
export ANTHROPIC_API_KEY="..."
cd ../working_dir
RUN_ID="clawmark-smoke-$(date -u +%Y%m%dT%H%M%SZ)"
uv run --project ../AutoSaddler \
  python -m autosaddler.v3.cli \
  --config ../AutoSaddler/configs/v3/clawmark_smoke.yaml \
  --run-id "$RUN_ID"
```

Runs are written under `working_dir/outputs/v3_clawmark/runs/<run-id>/`. Each task attempt keeps ClawMark's
log, `result.json` and agent messages under `evaluations/`.

### How runs are scored and retried

- A task that exceeds `scenario_timeout_seconds` is a task failure with score 0. To treat timeouts as
  infrastructure failures instead, set `timeout_is_task_failure: false`.
- Model-provider failures (rate limits, 5xx responses, broken connections) and benchmark state conflicts are
  retried up to `infrastructure_retries` times with backoff. A task that still fails is recorded as an
  execution error and does not count as a score.
- An unreachable Docker daemon, a full disk, or a benchmark setup failure (a stage error before the agent
  made any model call) stops the run after its retries. Fix the cause, then resume the run.
- A ClawMark run that ends without a `result.json` and shows none of these failures is a task failure with
  score 0.

### Optional: per-task model traces

With a `routing` block, each evaluation worker sends its model calls through its own capture proxy. AutoSaddler
then records per-task token usage, request and response bodies, and model calls, and it can detect a setup
failure that happened before any model call. The block takes the following settings:

- `clawopt_repo`, `proxy_config`, `proxy_port` and `served_model_id` (required).
- `api_base`, `api_key` and `environment` (optional): the address the agent uses to reach its proxy (it must
  contain `{proxy_port}`), the key it sends, and extra environment variables for the proxies and the sidecar.
- `start_sidecar` (optional, default `false`): also start a local sidecar that the proxies forward to, for
  example one that adds authentication for your model endpoint. With `start_sidecar: true`, set `sidecar_script`
  (a Python script; a relative path is resolved against `clawopt_repo`) and `sidecar_port_variable` (the name of
  the environment variable from which the script reads its port). The sidecar listens on `sidecar_port`
  (default `9040`).

Each worker uses port `proxy_port + worker`. Without `routing`, token usage is not recorded and provider
failures are detected only from ClawMark's own output.

## Terminal-Bench 2.0 (Terminus-2)

The `terminal_bench_2` plugin optimizes a Terminus-2 agent project on Terminal-Bench 2.0. Each candidate is a
commit of the project. The optimizer may edit `agents/` and `prompt-templates/` under `project_subdir`.
AutoSaddler runs each task as its own Harbor job (`harbor run -d terminal-bench@2.0 -e docker`) with the
candidate's agent class. A task scores 1 when the verifier reward is greater than 0 and 0 otherwise.

`configs/v3/terminal_bench_2_smoke.yaml` runs three training tasks and three development tasks (the smoke
manifests in `configs/datasets/TB2/`) for one optimization iteration. The full splits are described in
`configs/datasets/TB2/README.md`. Terminal-Bench tasks are long: `task_timeout_seconds` defaults to three hours
per Harbor job.

### 1. Prepare the harness project

`source_repo` is a Git checkout of the agent project. At `base_revision` (a full 40-character SHA) the project
must provide:

- `agents/gepa_terminus2.py` or `agents/baseline_terminus2.py` under `project_subdir`
  (`reference_examples/terminal_bench_2` by default), defining `AgentHarness`. A candidate's
  `agents.gepa_terminus2` takes precedence over the baseline; `agent_import_paths` changes this order.
- `agents/` and `prompt-templates/` tracked by Git. Candidates are Git trees, so the plugin rejects a writable
  path that `.gitignore` hides: new files there would never reach a candidate.

### 2. Prepare Harbor and Docker

`runtime_project_dir` is a directory whose `.venv/bin/harbor` is the Harbor CLI. AutoSaddler runs that
executable from the candidate's project directory. The same Python environment needs the agent project's
dependencies. Optimizer sessions use this environment too, so they can import and check the agent. Docker must
be available to Harbor. Harbor caches the downloaded task definitions in `harbor_task_cache` (default
`~/.cache/harbor/tasks`).

The diagnosis session gets private copies of the Harbor definitions of the current training batch. Optionally,
set `task_oracle_source` to a directory with one folder per task (its tests and reference solution), and the
session also gets private copies of the batch tasks' oracles. Development and test tasks are never shown.

### 3. Configure the agent's model and run

`model` is the LiteLLM model name that Harbor passes to the agent, and `api_base` is its endpoint. Set
`agent_kwargs` for other agent arguments; `reasoning_effort` defaults to `xhigh`. There are two
authentication modes:

- `auth_mode: api_key`: Harbor gets `api_key` and `api_base` as `OPENAI_API_KEY` and `OPENAI_API_BASE`.
  Credentials in AutoSaddler's own environment are not passed to Harbor, and `api_key` is recorded in the run's
  resolved config. Prefer an endpoint that adds the key itself (for example a local proxy) and keep
  `api_key: EMPTY`.
- `auth_mode: azure_cli_helper`: an Azure OpenAI deployment reached with Azure CLI tokens. `model` must start
  with `azure/`. Also set `azure_config_dir` (the Azure CLI profile to use) and `azure_resource` (the token
  audience of the endpoint). AutoSaddler wraps the candidate's agent so that tokens are refreshed during long
  tasks.

Then run:

```bash
export ANTHROPIC_API_KEY="..."
cd ../working_dir
RUN_ID="tb2-smoke-$(date -u +%Y%m%dT%H%M%SZ)"
uv run --project ../AutoSaddler \
  python -m autosaddler.v3.cli \
  --config ../AutoSaddler/configs/v3/terminal_bench_2_smoke.yaml \
  --run-id "$RUN_ID"
```

Runs are written under `working_dir/outputs/v3_terminal_bench_2/runs/<run-id>/`. Each attempt keeps Harbor's
log and trial directory (agent episodes, trajectory and verifier output) under `evaluations/`.

### How runs are scored and retried

- A trial exception (an agent or verifier timeout, a tmux error, a missing reward) is an ordinary task
  failure.
- A Harbor job that leaves no readable result, exits with an error, exceeds `task_timeout_seconds`, or fails
  with a model-provider exception is retried up to `infrastructure_retries` times with backoff. A task that
  still fails is recorded as an execution error and does not count as a score.
- An unreachable Docker daemon or a full host disk stops the run after its retries. Fix the cause, then resume
  the run.
