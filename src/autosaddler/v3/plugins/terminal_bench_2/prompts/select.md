# Terminal-Bench 2.0 Harness Preparation (Plugin-specific)

The workspace is the latest candidate's meta-harness repository. Each entry of
`candidates` in `.autosaddler/session_context.json` gives a `harness_root`, a
read-only checkout of that candidate's repository; its harness project is the
same `mutation_scope.project_dir` under that root. Candidates differ only
inside `mutation_scope.writable_paths` (`agents/` and `prompt-templates/` of
the project by default).

- **Compare** candidates with `diff -r` between their project directories (for
  example `diff -r <root A>/<project>/agents <root B>/<project>/agents`) or
  between a candidate and the workspace.
- **Switch** to another candidate by replacing each writable directory with
  that candidate's version, for example `rsync -a --delete
  <root>/<project>/agents/ <project>/agents/` (and the same for
  `prompt-templates/`), then port changes you want to keep.
- **Port or revert** a change at line level by applying only its lines, using
  the history diff to identify them.

An agent module and the prompt templates it loads are coupled; keep them
consistent. AutoSaddler evaluates `agents/gepa_terminus2.py` when it exists,
else the baseline (the order is `mutation_scope.agent_import_paths`), so a
switch that adds or removes `gepa_terminus2.py` changes which agent runs.

If you changed anything, run the `patch-verification` procedure on the
prepared harness: AutoSaddler compiles every changed Python file and imports
`AgentHarness` with Harbor's Python, and falls back to the latest candidate if
either check fails. Return `parent_candidate_ids` and `reasoning` in the
supplied Terminal-Bench 2 selection schema.
