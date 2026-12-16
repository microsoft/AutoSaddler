"""A deterministic ParetoSaddler run on the Meta-ARE plugin, shared by the research-branch session recorder and the V3
prompt/workspace parity test.

The run uses each side's real Meta-ARE components (Git harness space, verifier, evaluator and result normalizer,
evidence builder and prompt pack) with two test doubles: a Meta-ARE runner that writes scripted benchmark results and
traces instead of running the benchmark, and a coding agent that records every session it is given and makes
scripted edits. Like ``scenarios``, everything is built against one namespace: only
``record_paretosaddler_sessions.py`` builds the research (``v2``) side, in its own process with the research
branch's sources on ``PYTHONPATH``; the V3 test builds ``v3`` only and never imports V2.

The run (``capability_phase_iterations: 2``, two repetitions, four training and two development cases):

* seed ``baseline``: half the cases fail.
* iteration 0 (capability): diagnosis makes ``careful`` (every case passes, at a higher cost); promoted, and it joins
  the archive as a trade-off, so the archive is {seed, careful} and careful is current.
* iteration 1 (capability): preparation adds an app module under ``are/simulation/apps`` (the research scope),
  citing the seed as a donor; diagnosis makes ``concise`` (as accurate, cheaper); promoted. One development run of
  ``concise`` fails on its first runner attempt and is rerun alone (the research branch's single-key retry).
  ``concise`` dominates the archive.
* iteration 2 (steering): preparation edits ``hook.json`` with no donors left; diagnosis tightens the hook, and the
  child fails every case: declined.

The resume run is the same run with a rollout budget of ``RESUME_MAX_ROLLOUTS``, interrupted during iteration 1's
diagnosis, when iteration 1's training run has already spent the budget; it is then resumed with a new optimizer.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any

RUN_ID = "pareto-meta-are-sessions"
RESUME_RUN_ID = "pareto-meta-are-resume"
# Seed development (4 rollouts) and iteration 0 (train before, train after, development: 12) leave 16 < 18, so
# iteration 1 starts; its training run (4) spends the budget before its diagnosis is interrupted.
RESUME_MAX_ROLLOUTS = 18
INTERRUPTED_SESSION = ("diagnose_patch", 1)
FIXTURE = Path(__file__).parent / "golden_paretosaddler_sessions" / "meta_are.json"
FIXTURE_SCHEMA_VERSION = "autosaddler-v3-pareto-session-parity/v1"

PRICING = {"input_usd_per_million": 5.0, "cached_input_usd_per_million": 0.5, "output_usd_per_million": 30.0}
REPETITIONS = 2
CAPABILITY_PHASE_ITERATIONS = 2
MAX_ITERATIONS = 3
TRAIN_CASE_IDS = ("train-a", "train-b", "train-c", "train-d")
DEVELOPMENT_CASE_IDS = ("dev-a", "dev-b")

POLICY_PATH = "are/simulation/agents/default_agent/policy.py"
APP_PATH = "are/simulation/apps/calendar_app.py"
HOOK_PATH = "hook.json"
# The research branch's Meta-ARE mutation scope and the approved forbidden paths.
WRITABLE_PATHS = (
    "are/simulation/agents/default_agent",
    "are/simulation/agents/are_simulation_agent_config.py",
    "are/simulation/agents/agent_config_builder.py",
    "are/simulation/apps",
    "hook.json",
)
FORBIDDEN_PATHS = (
    "are/simulation/validation",
    "are/simulation/scenarios",
    "are/simulation/benchmark",
    "are/simulation/benchmark.py",
    "are/simulation/tests",
    "are/simulation/data",
    "are/simulation/data_handler",
    "are/simulation/checkpoint",
    "are/simulation/tutorials",
    "are/simulation/gui",
)

# Per harness label: which cases pass, and the task agent's calls per run as (prompt, cached, completion) tokens.
_OUTCOMES: dict[str, tuple[frozenset[str] | None, tuple[tuple[int, int, int], ...]]] = {
    "baseline": (frozenset({"train-a", "train-c", "dev-a"}), ((1000, 200, 100),)),
    "careful": (None, ((1000, 200, 100), (500, 100, 50))),
    "concise": (None, ((400, 100, 40),)),
    "concise+prepared": (None, ((400, 100, 40),)),
    "concise+tight": (frozenset(), ((200, 50, 20),)),
    # Only when a test rejects iteration 1's preparation, so careful stays current.
    "careful+prepared": (None, ((1000, 200, 100), (500, 100, 50))),
    "careful+tight": (frozenset(), ((200, 50, 20),)),
}
# (label, case, run number) whose first runner attempt raises inside the benchmark.
_FIRST_ATTEMPT_ERRORS = {("concise", "dev-b", 2)}


@dataclass(slots=True)
class Modules:
    ns: str
    domain: ModuleType
    models: ModuleType
    ports: ModuleType
    storage: ModuleType
    git: ModuleType
    evaluator: ModuleType
    evidence: ModuleType
    prompt_pack: ModuleType
    verification: ModuleType
    policies: ModuleType

    @classmethod
    def load(cls, ns: str) -> "Modules":
        base = f"autosaddler.{ns}"
        return cls(
            ns=ns,
            domain=importlib.import_module(f"{base}.core.domain"),
            models=importlib.import_module(f"{base}.prompting.models"),
            ports=importlib.import_module(f"{base}.core.ports"),
            storage=importlib.import_module(f"{base}.storage.local"),
            git=importlib.import_module(f"{base}.harness.git"),
            evaluator=importlib.import_module(f"{base}.plugins.meta_are.evaluator"),
            evidence=importlib.import_module(f"{base}.plugins.meta_are.evidence"),
            prompt_pack=importlib.import_module(f"{base}.plugins.meta_are.prompt_pack"),
            verification=importlib.import_module(f"{base}.plugins.meta_are.verification"),
            policies=importlib.import_module(f"{base}.core.policies"),
        )


@dataclass(slots=True)
class SessionRun:
    store: Any
    scenario: Any
    provider: "RecordingAgent"
    runner: "ScriptedMetaARERunner"
    harness: Any
    evaluator_options: dict[str, Any]


# --- the Meta-ARE benchmark double ------------------------------------------------------------------------------


def harness_label(root: Path) -> str:
    """The harness version: the policy's instruction, and the descriptions of its hooks."""
    instruction = (root / POLICY_PATH).read_text(encoding="utf-8").split('"')[1]
    hooks = json.loads((root / HOOK_PATH).read_text(encoding="utf-8"))["hooks"]["PreToolUse"]
    return "+".join([instruction, *(group["description"] for group in hooks)])


class ScriptedMetaARERunner:
    """Writes what the Meta-ARE benchmark would: result rows and HF/lite traces, with task-agent usage."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir.resolve()
        self.calls: list[dict[str, Any]] = []
        self._served: set[tuple[str, str, int]] = set()

    def run(self, *, materialized, cases, repetitions, attempt_dir, max_concurrent=None):
        try:
            label = harness_label(materialized.root)
        finally:
            materialized.release()
        attempt_dir = attempt_dir.resolve()
        self.calls.append(
            {
                "attempt_dir": attempt_dir.relative_to(self.run_dir).as_posix(),
                "label": label,
                "case_ids": [case.case_id for case in cases],
                "repetitions": repetitions,
                "max_concurrent": max_concurrent,
            }
        )
        output = attempt_dir / "output"
        hf_dir, lite_dir = output / "hf", output / "lite"
        hf_dir.mkdir(parents=True, exist_ok=True)
        lite_dir.mkdir(parents=True, exist_ok=True)
        passing, calls = _OUTCOMES[label]
        rows = []
        for case in cases:
            for run_number in range(1, repetitions + 1):
                key = (label, case.case_id, run_number)
                raised = key in _FIRST_ATTEMPT_ERRORS and key not in self._served
                self._served.add(key)
                success = passing is None or case.case_id in passing
                metadata: dict[str, Any] = {
                    "scenario_id": case.case_id,
                    "run_number": run_number,
                    "status": "failed" if raised or not success else "success",
                    "has_exception": raised,
                    "rationale": f"{label} {'answered' if success else 'missed'} the request",
                }
                if raised:
                    metadata["exception_type"] = "ConnectionError"
                    metadata["exception_message"] = "model endpoint reset the connection"
                rows.append(
                    {
                        "task_id": case.case_id,
                        "trace_id": f"/producer/{case.case_id}-{run_number}.json",
                        "score": 1.0 if success and not raised else 0.0,
                        "metadata": metadata,
                    }
                )
                name = f"{case.case_id}-{run_number}.json"
                (hf_dir / name).write_text(_hf_trace(case.case_id, run_number, raised), encoding="utf-8")
                (lite_dir / name).write_text(_lite_trace(case.case_id, metadata["rationale"], calls), encoding="utf-8")
        raw_results = output / "output.jsonl"
        raw_results.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
        return _RunResult(raw_results=raw_results, hf_trace_dir=hf_dir, lite_trace_dir=lite_dir)


@dataclass(frozen=True, slots=True)
class _RunResult:
    raw_results: Path
    hf_trace_dir: Path
    lite_trace_dir: Path


def _hf_trace(case_id: str, run_number: int, raised: bool) -> str:
    value = {
        "version": "are_simulation_v1",
        "judge_llm_usage_stats": {
            "total_llm_calls": 1,
            "prompt_tokens": [70],
            "completion_tokens": [30],
            "total_tokens": [100],
            "reasoning_tokens": [10],
            "completion_duration": [0.5],
        },
        "metadata": {
            "definition": {"scenario_id": case_id, "run_number": run_number, "has_exception": raised},
            "simulation": {"model_id": "task-model"},
            "annotation": {"validation_decision": "Valid"},
            "runner_config": {"judge_engine_config": {"model_name": "judge-model", "provider": "openai"}},
        },
        "events": [],
        "completed_events": [],
    }
    return json.dumps(value, sort_keys=True) + "\n"


def _lite_trace(case_id: str, rationale: str, calls: tuple[tuple[int, int, int], ...]) -> str:
    value = {
        "scenario_id": case_id,
        "validation_rationale": rationale,
        "per_agent_interaction_histories": {},
        "model_id": "task-model",
        "per_agent_llm_usage_stats": {
            "default": {
                "total_llm_calls": len(calls),
                "prompt_tokens": [call[0] for call in calls],
                "cached_input_tokens": [call[1] for call in calls],
                "completion_tokens": [call[2] for call in calls],
                "total_tokens": [call[0] + call[2] for call in calls],
                "reasoning_tokens": [0 for _ in calls],
                "completion_duration": [1.0 for _ in calls],
            }
        },
    }
    return json.dumps(value, sort_keys=True) + "\n"


# --- the coding agent double ------------------------------------------------------------------------------------


def _hook(description: str | None) -> str:
    groups = (
        []
        if description is None
        else [
            {
                "matcher": "send_message_to_user",
                "description": description,
                "hooks": [{"type": "reminder", "reminder": "Confirm the answer against the request first."}],
            }
        ]
    )
    return json.dumps({"hooks": {"PreToolUse": groups}}, indent=2, sort_keys=True) + "\n"


def _policy(instruction: str) -> str:
    return f'INSTRUCTION = "{instruction}"\n'


# (session kind as the coding agent sees it, iteration) -> edits; preparation is "prepare" in V3, "evolve" in research.
_EDITS: dict[tuple[str, int], dict[str, str]] = {
    ("diagnose_patch", 0): {POLICY_PATH: _policy("careful")},
    ("prepare", 1): {APP_PATH: '"""Calendar app helpers."""\n\nREMINDER = "confirm the date before booking"\n'},
    ("diagnose_patch", 1): {POLICY_PATH: _policy("concise")},
    ("prepare", 2): {HOOK_PATH: _hook("prepared")},
    ("diagnose_patch", 2): {HOOK_PATH: _hook("tight")},
}


class RecordingAgent:
    """Records each session's rendered specification and answers with scripted, schema-valid edits."""

    def __init__(self, m: Modules) -> None:
        self.m = m
        self.sessions: list[dict[str, Any]] = []

    async def run(self, request):
        spec = request.spec
        context = json.loads(spec.workspace_files[".autosaddler/session_context.json"])
        iteration = context["iteration"]
        preparation = "fixed_current_candidate_id" in context
        self.sessions.append(
            {
                "kind": spec.kind,
                "iteration": iteration,
                "system_context": spec.system_context,
                "task_prompt": spec.task_prompt,
                "skills": dict(spec.skills),
                "output_schema": _plain(spec.output_schema),
                "workspace_files": dict(sorted(spec.workspace_files.items())),
                "capabilities": sorted(spec.capabilities),
                "mutation_label": spec.mutation_label,
            }
        )
        edits = _EDITS.get(("prepare" if preparation else spec.kind, iteration), {})
        for relative, text in edits.items():
            path = request.workspace / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        if preparation:
            output: dict[str, Any] = {
                "schema_version": "autosaddler-meta-are-evolution/v1",
                "parent_ids": [context["fixed_current_candidate_id"]],
                "component_sources": {},
                "changed_paths": sorted(edits),
                "donor_candidate_ids": list(context["donor_candidate_ids"][:1]),
                "rationale": "Carry the donor's localized mechanism into the current candidate.",
            }
        elif spec.kind == "diagnose_patch":
            output = {
                "schema_version": "autosaddler-meta-are-diagnosis/v1",
                "intent": "Answer correctly with fewer task-agent calls.",
                "diagnosis": "The agent repeats exploration it does not need.",
                "expected_effect": "Accuracy holds or improves while cost falls.",
                "changed_paths": sorted(edits),
            }
        elif spec.kind == "reflect":
            output = {
                "schema_version": "autosaddler-meta-are-reflection/v1",
                "lessons": [
                    {
                        "scope": "global",
                        "statement": f"Iteration {context.get('owning_iteration', iteration)} changed cost and accuracy.",
                        "evidence_case_ids": list(context.get("train_case_ids", []))[:1],
                    }
                ],
            }
        else:
            raise AssertionError(f"Unexpected session kind: {spec.kind}")
        usage = self.m.models.Usage(input_tokens=5, output_tokens=3, model="fake-optimizer")
        return self.m.models.SessionResult(
            status="completed",
            structured_output=output,
            raw_response=json.dumps(output, sort_keys=True),
            tool_calls=(),
            usage=(usage,),
            cost=self.m.domain.Cost(sessions=1, input_tokens=5, output_tokens=3),
        )


class InterruptingAgent(RecordingAgent):
    """Interrupts the run (as a cancelled optimizer would be) when it receives ``INTERRUPTED_SESSION``."""

    async def run(self, request):
        context = json.loads(request.spec.workspace_files[".autosaddler/session_context.json"])
        if (request.spec.kind, context["iteration"]) == INTERRUPTED_SESSION:
            raise asyncio.CancelledError
        return await super().run(request)


def _plain(value: Any) -> Any:
    if isinstance(value, dict) or hasattr(value, "items"):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


# --- assembly ---------------------------------------------------------------------------------------------------


def _source_repo(root: Path) -> Path:
    repo = root / "meta-are"
    files = {
        POLICY_PATH: _policy("baseline"),
        "are/simulation/agents/default_agent/__init__.py": "",
        "are/simulation/apps/agent_user_interface.py": '"""The agent user interface."""\n',
        "are/simulation/benchmark.py": '"""Fixed benchmark."""\n',
        HOOK_PATH: _hook(None),
    }
    for relative, text in files.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "baseline",
        ],
        cwd=repo,
        check=True,
        env={**os.environ, "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z"},
    )
    return repo


def build(m: Modules, root: Path, run_id: str = RUN_ID) -> SessionRun:
    """The run's store and Meta-ARE components for namespace ``m``: everything except the optimizer itself."""
    run_dir = root / "run"
    store = m.storage.LocalRunStore(run_dir=run_dir, run_id=run_id)
    store.initialize(
        resolved_config={"schema_version": "autosaddler/regression"},
        resolved_entities={"resolved/component_graph.json": {"scenario": "meta_are", "provider": "recording"}},
    )
    train = tuple(m.domain.Case(case_id, "train", {}) for case_id in TRAIN_CASE_IDS)
    development = tuple(m.domain.Case(case_id, "development", {}) for case_id in DEVELOPMENT_CASE_IDS)
    harness = m.git.GitHarnessSpace(
        source_repo=_source_repo(root),
        base_revision="HEAD",
        store_root=run_dir / "candidates",
        worktree_root=run_dir / "worktrees",
        writable_paths=tuple(PurePosixPath(path) for path in WRITABLE_PATHS),
        forbidden_paths=tuple(PurePosixPath(path) for path in FORBIDDEN_PATHS),
        verifier=m.verification.MetaAREVerifier(
            import_check="", verification_timeout_seconds=60.0, train_case_ids=TRAIN_CASE_IDS
        ),
    )
    runner = ScriptedMetaARERunner(run_dir)
    evaluator_options = {
        "harness_space": harness,
        "runner": runner,
        "evaluator_fingerprint": "meta-are/v1:session-parity",
        "artifact_root": run_dir,
        "infrastructure_retries": 1,
    }
    scenario = m.ports.ScenarioComponents(
        name="meta_are",
        version="1",
        harness_space=harness,
        evaluator=None,  # set by the side that builds the optimizer
        evidence_builder=None,
        prompt_pack=None,
        train_cases=train,
        development_cases=development,
        required_capabilities=frozenset({"read_workspace", "edit_workspace", "run_commands", "load_skills"}),
        evaluation_repetitions=REPETITIONS,
    )
    return SessionRun(
        store=store,
        scenario=scenario,
        provider=RecordingAgent(m),
        runner=runner,
        harness=harness,
        evaluator_options=evaluator_options,
    )


def record(run: SessionRun) -> dict[str, Any]:
    """The recorded sessions and benchmark requests of a finished run."""
    return {
        "schema_version": FIXTURE_SCHEMA_VERSION,
        "run_id": RUN_ID,
        "sessions": run.provider.sessions,
        "runner_calls": run.runner.calls,
    }


def run_records(store: Any) -> dict[str, Any]:
    """What the run recorded besides the sessions: iteration starts and ends, and the Pareto projections."""
    snapshot = json.loads((store.run_dir / "snapshot.json").read_text(encoding="utf-8"))
    return {
        "iteration_started": [dict(event.payload) for event in store.events_of_type("IterationStarted")],
        "completed_iterations": [event.payload["iteration"] for event in store.events_of_type("IterationCompleted")],
        "run_interrupted": len(store.events_of_type("RunInterrupted")),
        "snapshot_status": snapshot["status"],
        "snapshot_pareto": snapshot.get("pareto"),
        "evolution_dag": json.loads((store.run_dir / "evolution_dag.json").read_text(encoding="utf-8")),
    }
