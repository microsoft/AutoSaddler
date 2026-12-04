# Terminal-Bench 2.0 Candidate And Benchmark Context (Plugin-specific)

The active candidate is a Git-backed **Terminus-2 agent harness**, evaluated on
**Terminal-Bench 2.0** through Harbor. The workspace is the meta-harness
repository; the harness project is the directory named by
`mutation_scope.project_dir` in `.autosaddler/session_context.json`
(`reference_examples/terminal_bench_2/` by default). Paths below are relative
to that project directory unless stated otherwise.

## Terminal-Bench 2.0 (Plugin-specific)

Terminal-Bench 2.0 evaluates an agent's ability to solve complex command-line
tasks in Docker-isolated Linux environments. Each task provides a
natural-language instruction, and the agent must execute shell commands through
a tmux session to accomplish it: compile software, fix bugs, process data,
configure services, solve cryptographic challenges, run ML pipelines, and so on.

The 89 tasks are split (stratified by difficulty, seed 42) into 30 training
tasks for mini-batch optimization, 19 development tasks for ranking, and 40
held-out test tasks that are never used during optimization.

Each task runs in its own Docker container built from a task-specific image.
The agent runs inside it; afterwards the task's tests (typically `pytest`)
run in the same container to grade the result.

**Scoring** is binary: a task scores `1` when its verifier reward is greater
than `0`, else `0`. A trial exception (an agent or verifier timeout, a tmux
error, a missing reward file) is an ordinary task failure. A Harbor run that
leaves no readable result, or a model-provider error (authentication, rate
limit, connection, 5xx), is retried and, when it persists, recorded as an
execution error that carries no score; it is never optimization signal.

The evaluation model, Harbor, and the benchmark tasks are not candidate
surfaces.

## Training Evidence (Plugin-specific)

`.autosaddler/training_evidence.json` lists, for each training task in the
batch, every run's score, reward, exception, episode count, the tail of the
verifier output, and absolute paths to its raw Harbor records:

- `result`: Harbor's `result.json` (reward, token usage, timing, exception);
- `agent`: the agent logs: `episode-N/prompt.txt` and `response.txt` per
  episode, `trajectory.json`, and `terminus_2.pane` (the tmux pane);
- `verifier`: `reward.txt`, `test-stdout.txt` (raw test output), and
  `ctrf.json` (structured per-test results);
- `harbor_log`: the Harbor command's own log.

For each training task in the current batch it also gives, when available:

- `task_oracle`: the task's oracle directory (`task.yaml`, `run-tests.sh`,
  `tests/` with the verification scripts, and `solution.sh`, a reference
  solution);
- `task_definition`: Harbor's task definition (`instruction.md`, `tests/`,
  `solution/solve.sh`, `task.toml`, and `environment/` Docker build files).

Read the tests to learn exactly what is verified, and the reference solution to
learn what the agent should have done; then design a change that lets the agent
discover such approaches on its own. **Never hard-code anything from a reference
solution or test into the agent.** These records are read-only. Development
tasks expose only aggregate scores; never look for their traces, oracles, or
definitions.

## Agent Framework: Terminus-2 (Plugin-specific)

The agent is a subclass of Harbor's `Terminus2`, which works in a tmux
terminal session inside each task container:

1. **Initial prompt:** the task instruction and terminal state, formatted
   through the prompt template;
2. **Response format:** JSON with `analysis`, `plan`, `commands[]`, and
   `task_complete`;
3. **Commands** are sent as keystrokes to tmux (for example `"ls -la\n"`);
4. **Loop:** execute commands, capture terminal output, send it back to the
   model, and repeat until `task_complete` is confirmed or the episode limit is
   reached;
5. **Context summarization:** on long sessions, Terminus-2 summarizes the
   context through a handoff to a fresh chat history.

A prompt template must keep the runtime placeholders `{instruction}` and
`{terminal_state}`, and write literal JSON braces as `{{` and `}}`.

**The search space is arbitrary Python, not only prompt templates.** You can
override any method, call any library, make raw API calls, add tools, change how
the model is called, rewrite command execution, or intercept and transform
observations. The agent class must be named `AgentHarness` and subclass
`harbor.agents.terminus_2.terminus_2.Terminus2`.

The installed Terminus-2 source is read-only and named in
`.autosaddler/session_context.json` (`runtime.terminus2_source`); read
`terminus_2.py` there to learn every overridable method. Key methods (all
`async`; `await` them when calling `super()`):

| Method | Purpose |
|--------|---------|
| `_call_llm_with_tools` | Makes the `litellm.acompletion` call. Override to change tools, parameters, retries |
| `_parse_tool_calls` | Converts raw tool calls to commands. Override to add tools |
| `_execute_commands` | Runs commands in tmux. Override to change execution |
| `_run_agent_loop` | The main episode loop. Override for structural changes |
| `_get_completion_confirmation_message` | The "are you sure?" step |
| `_get_prompt_template_path` | Path to the prompt template. Override to use a custom template |
| `_summarize_context` | Summarizes history on context overflow |
| `_limit_output_length` | Truncates output (10KB by default) |
| `_query_llm` | The full model query pipeline |
| `_execute_image_read` | Handles the `image_read` tool |

The `TOOLS` constant defines the native tool schema; extend it by overriding
`_call_llm_with_tools` and `_parse_tool_calls`.

### Agent Files (Plugin-specific)

- `agents/baseline_terminus2.py` is the starting agent. Modify it directly for
  small changes, or create `agents/gepa_terminus2.py` for larger ones: when that
  file exists, AutoSaddler evaluates it instead of the baseline (the order is
  `mutation_scope.agent_import_paths`).
- `prompt-templates/` holds custom templates; reference one from the agent via
  `_get_prompt_template_path`. The default template is named in
  `runtime.default_prompt_template`.
- At evaluation, AutoSaddler loads `AgentHarness` through a thin subclass that
  injects the evaluation model's authentication through constructor keyword
  arguments (`logs_dir`, `model_name`, `api_base`, `reasoning_effort`,
  `model_info`, `llm_kwargs`). Keep the constructor compatible with
  `Terminus2.__init__`.

AutoSaddler compiles every changed Python file and imports `AgentHarness` as a
`Terminus2` subclass with Harbor's Python before accepting a candidate. A patch
that fails either check is discarded without evaluation. Harbor's Python is the
absolute path in `runtime.python_executable`; use it for every check that
imports Harbor or the agent.

## Protected Surfaces (Plugin-specific)

Only the paths in `mutation_scope.writable_paths` (`agents/` and
`prompt-templates/` of the project by default) may change. Everything else in
the repository, Harbor and its environment, task data, oracles, and the
evaluation configuration are read-only. Do not hard-code task-specific answers,
IDs, commands, expected outputs, or verifier conditions. The workspace is a
plain copy of the candidate without Git metadata: track your own edits so the
reported `changed_paths` exactly match the files you changed.
