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
| `clawmark` | OpenClaw source (Git) | ClawMark | `configs/v3/clawmark_smoke.yaml` |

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
