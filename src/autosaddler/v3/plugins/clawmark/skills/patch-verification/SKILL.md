---
name: patch-verification
description: "Use after applying an OpenClaw patch to verify scope, the touched TypeScript contract, focused tests, lint, typecheck, build, agent-facing text, and the OpenClaw config."
---

# OpenClaw Patch Verification (Plugin-specific)

Apply the core verification baseline, then verify the smallest OpenClaw
surface that can falsify the patch, broadening only when the touched contract
requires it. Fix only what would crash or behave incorrectly; do not change the
patch's intent. AutoSaddler rebuilds every candidate with
`mutation_scope`'s build command and validates the OpenClaw config after the
session; do not claim those checks ran from inside the session.

## Scope (Plugin-specific)

- The workspace has no Git metadata. List exactly the files you changed, and
	confirm none is under a forbidden path (`tasks/`, `node_modules/`, `dist/`).
- Remove debug statements, commented-out code, and formatter churn in
	unrelated files.

## TypeScript Contract (Plugin-specific)

Read every modified function and its direct callers. Check type and return
consistency, backward compatibility of tool arguments, config fields, events,
and plugin SDK exports, error handling and cleanup, and registration of new
tools, hooks, commands, or providers.

## Checks (Plugin-specific)

Install dependencies with the session's build command before running checks.

1. **Focused tests:** run the modified or neighboring `*.test.ts` files.
	Positional paths can be filtered out by the repository's project routing;
	pass an exact JSON array through `OPENCLAW_VITEST_INCLUDE_FILE`:

	```bash
	node -e 'require("node:fs").writeFileSync("/tmp/openclaw-target-tests.json", JSON.stringify(process.argv.slice(1)))' \
	  src/path/one.test.ts
	OPENCLAW_VITEST_INCLUDE_FILE=/tmp/openclaw-target-tests.json \
	  node scripts/run-vitest.mjs run --config test/vitest/vitest.unit-fast.config.ts
	```

	`No test files found` is a failure, not evidence.
2. **Targeted lint:** `pnpm exec oxlint <changed-ts-files>`.
3. **Typecheck:** `pnpm tsgo` for `src/**` changes (`pnpm tsgo:prod` when
	extension production code or a shared plugin contract changed).
4. **Build:** `pnpm build` must exit zero and produce `dist/`.

Repository-wide `pnpm check` or `pnpm lint` may fail on files the patch did not
touch. Call such a failure pre-existing only if the unmodified parent fails the
same way; never fix unrelated failures as part of the candidate.

## Agent-Facing Text And Config (Plugin-specific)

- Parameter names and examples match the implementation; no stale tool names,
	return shapes, or copied constraints remain.
- Rendered prompts have no missing placeholders, broken interpolation, or
	conflicting rules.
- Parse changed JSON with Node, and the OpenClaw config as YAML. Hook matchers
	and handlers follow the neighboring registered shape.

Return only when focused tests, targeted lint, the required typecheck, and the
build pass, and `changed_paths` matches the files you changed.
