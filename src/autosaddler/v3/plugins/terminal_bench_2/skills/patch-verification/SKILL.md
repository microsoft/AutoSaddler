---
name: patch-verification
description: "Use after applying a Terminus-2 agent patch to verify scope, Python syntax and imports, the AgentHarness contract, prompt templates, and bounded behavior."
---

# Terminus-2 Patch Verification (Plugin-specific)

Apply the core verification baseline, then check the smallest surface that can
falsify the patch. Fix only what would crash or behave incorrectly; do not
change the patch's intent. AutoSaddler compiles every changed Python file and
imports `AgentHarness` with Harbor's Python after the session; do not claim
those checks ran from inside the session, but run them yourself first.

## Scope (Plugin-specific)

- The workspace has no Git metadata. List exactly the files you changed, and
	confirm each is under `mutation_scope.writable_paths`.
- No optimizer files, task data, oracles, Harbor files, tests, verifiers,
	environment files, or credentials changed.
- No task-specific logic: no task IDs, copied instructions, expected outputs,
	reference solutions, or verifier conditions.

## Checks (Plugin-specific)

Run these from the project directory (`mutation_scope.project_dir`) with
Harbor's Python, the absolute path in `runtime.python_executable` of
`.autosaddler/session_context.json` (written `$PY` below). Another Python
(`python`, `python3`, or a `PYTHONPATH` pointing at Harbor's site-packages)
cannot import Harbor and gives misleading failures.

1. **Syntax:** compile every changed Python file without writing bytecode:
	`$PY -B -c "import sys; [compile(open(f).read(), f, 'exec') for f in
	sys.argv[1:]]" agents/<file>.py`.
2. **Import:** `PYTHONPATH=. $PY -B -c "from agents.<module> import
	AgentHarness; from harbor.agents.terminus_2 import Terminus2;
	assert issubclass(AgentHarness, Terminus2)"` for the module AutoSaddler
	will load (`agents/gepa_terminus2.py` when it exists, else the baseline).
3. **Overrides:** every overridden method keeps the base signature, is `async`
	where the base is, and awaits `super()` calls.
4. **Templates:** a changed prompt template keeps `{instruction}` and
	`{terminal_state}`, escapes literal braces, and formats without
	`KeyError` (`template.format(instruction="x", terminal_state="y")`).
5. **Bounds:** exception paths, retries, waits, and completion logic are
	bounded and cannot loop forever.

Do not bypass or weaken a failed check: repair the patch or leave the
candidate unchanged. Return only when the checks pass and `changed_paths`
matches the files you changed.
