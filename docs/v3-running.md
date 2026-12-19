# Running AutoSaddler V3

V3 is the next version of the optimization engine. It is under review and has not replaced V2 yet. It keeps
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
| `method` | The optimization recipe (`type: autosaddler`) and its `settings` |
| `scenario` | Plugin type and its settings: sources, datasets, evaluator and mutable harness surface |
| `optimization` | Task selection, acceptance, development gate, ranking, budget, session retries and timeouts |
| `provider` | Optimizer provider (`claude`, `copilot`, `codex` or `fake`), capabilities and settings |
| `storage` | Durable run root; a relative `run_root` is resolved against the config file |

Configuration is strict and fail-closed. Unknown keys are rejected, and so are settings that do not match the
scenario (for example a missing dataset file or a revision that is not a full commit). A run ID can be resumed
only when every resolved input is byte-identical.

Scenario plugins available in V3:

| Plugin | Harness | Benchmark | Example config |
|---|---|---|---|
| `fake` | Structured component map | Synthetic cases | `configs/v3/local_template.yaml` |
| `meta_are` | Meta-ARE default ReAct agent (Git) | GAIA2 | `configs/v3/meta_are_smoke.yaml` |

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

Clone the adapted Meta-ARE repository at the revision pinned by the config:

```bash
cd ..
git clone https://github.com/pshlego/Meta-ARE.git Meta-ARE
git -C Meta-ARE checkout --detach 395d1dd512add1e3aeb5a6a092490768b51e3ce5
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
a Copilot provider takes `model`, `reasoning_effort` and an optional custom `provider` block with `type`,
`base_url`, `wire_api`, `model_id` and `wire_model`.
