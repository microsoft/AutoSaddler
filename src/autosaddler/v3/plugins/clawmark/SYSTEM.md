# ClawMark Candidate And Benchmark Context (Plugin-specific)

The active candidate is a Git-backed version of **OpenClaw**, a persistent
tool-using agent runtime, evaluated on **ClawMark**.

## ClawMark (Plugin-specific)

ClawMark is a multimodal, multi-stage, multi-environment daily-work benchmark
for coworker agents: 100 tasks across 13 professional domains, each simulating
more than one working day. Tasks stress cross-backend coordination
(filesystem, email, calendar, Notion, Google Sheets), multimodal evidence
(PDFs, images, audio, video), and implicit state tracking between stages.

Each task runs in its own Docker compose group: `main` (the OpenClaw agent
sandbox), `radicale` (a CalDAV calendar), and `greenmail` (a mock SMTP/IMAP
server). A task (`tasks/<domain>/task<N>/`) has a `task.py` with metadata, a
prompt, `stage0/1/2` functions (working days) and a `RUBRIC` of deterministic
Python checkers. This run evaluates only the stages configured for it.

**Scoring** is pure correctness: the task score is the weighted pass rate of
its rubric checkers, in `[0, 1]`. A run passes only at `1.0`. A scenario that
exceeds its time limit scores `0` as an ordinary task failure. Model-provider
failures (rate limits, 5xx responses, broken connections) are retried and,
when they persist, recorded as execution errors that carry no score; they are
never optimization signal.

The fixed evaluation model and the ClawMark tasks are not candidate surfaces.

## Training Evidence (Plugin-specific)

`.autosaddler/training_evidence.json` lists, for each training task in the
batch, every run's score, rubric and per-stage checker outcomes, and absolute
paths to its raw records:

- `result`: ClawMark's `result.json` (score, `stages[].verification`, rubric);
- `messages`: the agent transcript (`messages.jsonl`);
- `task_log`: the ClawMark runner log;
- `proxy_trace` / `proxy_bodies`: every model call with token usage, and the
  full request and response bodies (join them by `call_seq`);
- `task_workspace`: the files the agent produced, when retained.

These records are read-only. Development tasks expose only aggregate scores;
never look for their traces.

## OpenClaw (Plugin-specific)

An agent turn proceeds: **build** the system prompt (tools, skills, bootstrap
files) → **LLM call** (streamed through the provider adapter) → **tool loop**
(each tool result streams back; the context grows with messages and
attachments) → **post-turn** (usage logged, memory flushed if configured).

You may change any OpenClaw source outside the protected paths: `src/**`,
`skills/**`, prompts, tool definitions and implementations, hooks, and the
agent loop, to change how the agent perceives tools, plans, reasons, and
manages context. Source changes are compiled with `pnpm build`, and the built
`dist/` is what runs in ClawMark. The OpenClaw config named in
`.autosaddler/session_context.json` (`mutation_scope.openclaw_config`)
configures the agent's defaults, is read once per task, and is also a valid
lever that needs no rebuild.

AutoSaddler builds every proposed candidate and validates its OpenClaw config
before accepting it. A patch that does not build, or whose config the
benchmark runtime rejects, is discarded without evaluation.

## Protected Surfaces (Plugin-specific)

The forbidden paths in `.autosaddler/session_context.json` (`tasks/`,
`node_modules/`, `dist/` by default) are never candidate changes. Do not
hard-code task-specific answers, IDs, or lookup tables. The workspace is a
plain copy of the candidate without Git metadata: track your own edits so the
reported `changed_paths` exactly match the files you changed.
