"""Deterministic fake-plugin scenarios shared by the V2 golden recorder and the V3 regression tests.

Each scenario is built against one package namespace ("v2" or "v3"). V3 copies V2's foundation modules under
the same relative module paths, so the same builder can assemble either side without V3 importing V2.
The V3 regression tests only ever pass ``ns="v3"``; only the recorder script passes ``ns="v2"``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType
from typing import Any

GOLDEN_DIR = Path(__file__).parent / "golden"
GOLDEN_SCHEMA_VERSION = "autosaddler-v3-regression-golden/v1"

# Payload keys whose values depend on wall-clock time or on the process invocation, not on decisions.
VOLATILE_PAYLOAD_KEYS = frozenset({"wall_seconds", "run_invocation_id"})
# Run-level interruption/failure events embed the random invocation ID in their operation IDs.
_INVOCATION_IN_OPERATION = re.compile(r"(:run:)[0-9a-f]{32}(:)")


class InjectedInterruption(RuntimeError):
    """Raised by a store transition hook to simulate a crash after a given event."""


@dataclass(slots=True)
class Modules:
    domain: ModuleType
    policies: ModuleType
    fake_plugin: ModuleType
    fake_provider: ModuleType
    models: ModuleType
    storage: ModuleType

    @classmethod
    def load(cls, ns: str) -> "Modules":
        if ns not in {"v2", "v3"}:
            raise ValueError(f"Unknown namespace: {ns}")
        base = f"autosaddler.{ns}"
        return cls(
            domain=importlib.import_module(f"{base}.core.domain"),
            policies=importlib.import_module(f"{base}.core.policies"),
            fake_plugin=importlib.import_module(f"{base}.plugins.fake"),
            fake_provider=importlib.import_module(f"{base}.providers.fake"),
            models=importlib.import_module(f"{base}.prompting.models"),
            storage=importlib.import_module(f"{base}.storage.local"),
        )


@dataclass(slots=True)
class ScenarioRun:
    """Everything needed to run one scenario, independent of which optimizer runs it."""

    store: Any
    scenario: Any
    provider: Any
    policies: Any
    ledger: Any
    engine_options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    name: str
    description: str
    build: Callable[[Modules, Path, Callable[[Any], None] | None], ScenarioRun]
    # For crash/resume scenarios: the transition count after which the first invocation is interrupted.
    interrupt_after_transition: int | None = None


def _settings(m: Modules, *, baseline=None, train=("train-a", "train-b"), dev=("dev-a", "dev-b")):
    return m.fake_plugin.FakeScenarioSettings(
        baseline=baseline or {"instruction": "baseline"},
        target_component="instruction",
        improved_text="improved",
        train_case_ids=tuple(train),
        development_case_ids=tuple(dev),
    )


def _store(m: Modules, run_dir: Path, run_id: str, hook=None):
    store = m.storage.LocalRunStore(run_dir=run_dir, run_id=run_id, transition_hook=hook)
    store.initialize(
        resolved_config={"schema_version": "autosaddler/regression"},
        resolved_entities={"resolved/component_graph.json": {"scenario": "fake", "provider": "fake"}},
    )
    return store


def _policies(m: Modules, *, batch_size=2, max_iterations=1, max_rollouts=100, acceptance=None, task_selection=None):
    p = m.policies
    # V2 names the training-batch rule and the final ranking "acceptance" and "ranking"; V3 calls them the gate and
    # the final selection. The policies are the same.
    names = {field.name for field in dataclasses.fields(p.PolicyBundle)}
    gate_key, final_key = ("gate", "final_selection") if "gate" in names else ("acceptance", "ranking")
    return p.PolicyBundle(
        task_selection=task_selection or p.FixedTaskSelectionPolicy(batch_size=batch_size),
        development=p.FullOnAcceptDevelopment(),
        budget=p.BudgetPolicy(max_rollouts=max_rollouts, max_iterations=max_iterations),
        **{gate_key: acceptance or p.MatchedValidStrictImprovement(), final_key: p.MeanDevelopmentRanking()},
    )


def _base(m: Modules, run_dir: Path, run_id: str, hook, *, settings=None, **policy_options) -> ScenarioRun:
    store = _store(m, run_dir, run_id, hook)
    ledger = m.fake_provider.PaidWorkLedger(run_dir / "audit/fake_paid_work.jsonl")
    scenario = m.fake_plugin.build_fake_components(
        settings=settings or _settings(m),
        run_dir=run_dir,
        store=store,
        ledger=ledger,
    )
    return ScenarioRun(
        store=store,
        scenario=scenario,
        provider=m.fake_provider.FakeAgentProvider(ledger),
        policies=_policies(m, **policy_options),
        ledger=ledger,
    )


def _with_response(m: Modules, spec, response: Mapping[str, Any]):
    return replace(
        spec,
        workspace_files={
            **spec.workspace_files,
            ".autosaddler/fake_response.json": m.domain.canonical_json(response) + "\n",
        },
    )


# --- scenarios -------------------------------------------------------------------------------------------------


def accept_single(m, run_dir, hook):
    run = _base(m, run_dir, "accept-run", hook)
    run.scenario = replace(run.scenario, evaluation_repetitions=3)
    run.engine_options = {
        "diagnosis_patch_timeout_seconds": 11,
        "selection_timeout_seconds": 12,
        "reflection_timeout_seconds": 13,
    }
    return run


def decline(m, run_dir, hook):
    class DeclineImprovement(m.policies.MatchedValidStrictImprovement):
        def compare(self, parent, child):
            verdict = super().compare(parent, child)
            return replace(verdict, accepted=False, reason="deliberate test decline")

    return _base(
        m,
        run_dir,
        "decline-run",
        hook,
        settings=_settings(m, dev=("dev-a",)),
        acceptance=DeclineImprovement(),
    )


def _latest_parent_prompt_pack(m):
    class LatestParentPromptPack(m.fake_plugin.FakePromptPack):
        def session(self, kind, context):
            spec = super().session(kind, context)
            if kind != "evolve":
                return spec
            candidate_ids = context["candidate_ids"]
            if len(candidate_ids) == 1:
                response = {
                    "schema_version": "autosaddler-evolution/v1",
                    "parent_ids": [candidate_ids[0]],
                    "component_sources": {},
                    "rationale": "Only the seed candidate exists.",
                }
            else:
                response = {
                    "schema_version": "autosaddler-evolution/v1",
                    "parent_ids": [candidate_ids[0], candidate_ids[-1]],
                    "component_sources": {"instruction": candidate_ids[-1]},
                    "rationale": "Graft the measured instruction improvement onto the seed base.",
                }
            return _with_response(m, spec, response)

    return LatestParentPromptPack(target_component="instruction", improved_text="improved")


def two_iterations_with_reflection(m, run_dir, hook):
    run = _base(
        m,
        run_dir,
        "deferred-order-run",
        hook,
        settings=_settings(m, train=("train-a", "train-b", "train-c", "train-d"), dev=("dev-a",)),
        max_iterations=2,
    )
    run.scenario = replace(run.scenario, prompt_pack=_latest_parent_prompt_pack(m))
    return run


def empty_mutation(m, run_dir, hook):
    class NoProposalPromptPack(m.fake_plugin.FakePromptPack):
        def session(self, kind, context):
            spec = super().session(kind, context)
            if kind != "diagnose_patch":
                return spec
            return _with_response(
                m,
                spec,
                {
                    "schema_version": "autosaddler-diagnosis-patch/v1",
                    "updates": {},
                    "diagnosis": "No defensible edit exists.",
                },
            )

    run = _base(m, run_dir, "no-proposal-run", hook)
    run.scenario = replace(
        run.scenario,
        prompt_pack=NoProposalPromptPack(target_component="instruction", improved_text="improved"),
    )
    return run


def provider_exception_retry(m, run_dir, hook):
    run = _base(m, run_dir, "session-retry-run", hook)

    class FailOnceProvider:
        def __init__(self, delegate) -> None:
            self.delegate = delegate
            self.calls = 0

        async def run(self, request):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient provider failure")
            return await self.delegate.run(request)

    run.provider = FailOnceProvider(run.provider)
    return run


def all_pass_early_exit(m, run_dir, hook):
    return _base(m, run_dir, "all-pass-run", hook, settings=_settings(m, baseline={"instruction": "improved"}))


def composition_all_pass(m, run_dir, hook):
    class CompositionPromptPack(m.fake_plugin.FakePromptPack):
        def session(self, kind, context):
            spec = super().session(kind, context)
            candidate_ids = context.get("candidate_ids", [])
            if kind == "diagnose_patch":
                response = {
                    "schema_version": "autosaddler-diagnosis-patch/v1",
                    "updates": {"instruction": "improved", "detail": "candidate detail"},
                    "diagnosis": "Both baseline components need clarification.",
                }
            elif kind == "evolve" and len(candidate_ids) > 1:
                response = {
                    "schema_version": "autosaddler-evolution/v1",
                    "parent_ids": [candidate_ids[0], candidate_ids[-1]],
                    "component_sources": {"instruction": candidate_ids[-1]},
                    "rationale": "Graft only the measured instruction improvement.",
                }
            else:
                return spec
            return _with_response(m, spec, response)

    run = _base(
        m,
        run_dir,
        "composition-pass-run",
        hook,
        settings=_settings(
            m,
            baseline={"instruction": "baseline", "detail": "baseline detail"},
            train=("train-a", "train-b", "train-c", "train-d"),
            dev=("dev-a",),
        ),
        max_iterations=2,
    )
    run.scenario = replace(
        run.scenario,
        prompt_pack=CompositionPromptPack(target_component="instruction", improved_text="improved"),
    )
    return run


def seed_exhausts_budget(m, run_dir, hook):
    return _base(
        m,
        run_dir,
        "seed-budget-run",
        hook,
        settings=_settings(m, train=("train-a",), dev=("dev-a",)),
        batch_size=1,
        max_iterations=5,
        max_rollouts=1,
    )


def _failing_kind(kind: str):
    def build(m, run_dir, hook):
        run = _base(m, run_dir, f"{kind}-failure-run", hook)
        delegate = run.provider

        class FailSessionKindProvider:
            async def run(self, request):
                if request.spec.kind == kind:
                    return m.models.SessionResult(
                        status="failed",
                        structured_output=None,
                        raw_response="",
                        tool_calls=(),
                        usage=(),
                        cost=m.domain.Cost(sessions=1),
                        error=f"persistent {kind} failure",
                    )
                return await delegate.run(request)

        run.provider = FailSessionKindProvider()
        return run

    return build


def reflection_provenance_retry(m, run_dir, hook):
    run = _base(
        m,
        run_dir,
        "reflection-provenance-run",
        hook,
        settings=_settings(m, train=("train-a",), dev=("dev-a",)),
        batch_size=1,
    )
    delegate = run.provider

    class InvalidThenValidReflectionProvider:
        def __init__(self) -> None:
            self.reflection_calls = 0

        async def run(self, request):
            result = await delegate.run(request)
            if request.spec.kind != "reflect":
                return result
            self.reflection_calls += 1
            if self.reflection_calls != 1:
                return result
            output = dict(result.structured_output or {})
            output["lessons"] = [
                {"scope": "global", "statement": "Invalid development provenance.", "evidence_case_ids": ["dev-a"]}
            ]
            return replace(result, structured_output=output, raw_response=m.domain.canonical_json(output))

    run.provider = InvalidThenValidReflectionProvider()
    run.engine_options = {"session_retries": 1}
    return run


def epoch_shuffled_two_iterations(m, run_dir, hook):
    run = _base(
        m,
        run_dir,
        "epoch-shuffled-run",
        hook,
        settings=_settings(m, train=("train-a", "train-b", "train-c"), dev=("dev-a",)),
        max_iterations=2,
        task_selection=m.policies.EpochShuffledTaskSelectionPolicy(batch_size=2, seed=7),
    )
    run.scenario = replace(run.scenario, prompt_pack=_latest_parent_prompt_pack(m))
    return run


def _resume_base(m, run_dir, hook):
    run = _base(
        m,
        run_dir,
        "resume-run",
        hook,
        settings=_settings(m, train=("train-a", "train-b", "train-c", "train-d"), dev=("dev-a",)),
        max_iterations=2,
    )
    run.scenario = replace(run.scenario, prompt_pack=_latest_parent_prompt_pack(m))
    return run


SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec("accept_single", "One iteration whose patch is accepted.", accept_single),
    ScenarioSpec("decline", "The acceptance rule declines the child; the parent stays.", decline),
    ScenarioSpec(
        "two_iterations_with_reflection",
        "Two iterations; reflection from iteration 0 settles before iteration 1; composition in iteration 1.",
        two_iterations_with_reflection,
    ),
    ScenarioSpec("empty_mutation", "The diagnosis proposes no edit, so the mutation is rejected.", empty_mutation),
    ScenarioSpec("provider_exception_retry", "The first session raises and is retried.", provider_exception_retry),
    ScenarioSpec("all_pass_early_exit", "Every training task already succeeds: early exit.", all_pass_early_exit),
    ScenarioSpec("composition_all_pass", "A composed working harness passes every task.", composition_all_pass),
    ScenarioSpec("seed_exhausts_budget", "The seed evaluation exhausts the rollout budget.", seed_exhausts_budget),
    ScenarioSpec("evolve_retries_exhausted", "Parent selection fails every retry; the run fails.", _failing_kind("evolve")),
    ScenarioSpec(
        "diagnosis_retries_exhausted",
        "Diagnosis fails every retry; the mutation is rejected.",
        _failing_kind("diagnose_patch"),
    ),
    ScenarioSpec(
        "reflection_abandoned", "Reflection fails every retry; the deferred work is abandoned.", _failing_kind("reflect")
    ),
    ScenarioSpec(
        "reflection_provenance_retry",
        "Reflection cites a development case, is rejected and retried.",
        reflection_provenance_retry,
    ),
    ScenarioSpec(
        "epoch_shuffled_two_iterations",
        "Epoch-shuffled batches across an epoch boundary; the fake ledger stops iteration 1 on a repeated rollout.",
        epoch_shuffled_two_iterations,
    ),
    ScenarioSpec("resume_after_t20", "Crash after transition 20, then resume.", _resume_base, 20),
    ScenarioSpec("resume_after_t45", "Crash after transition 45, then resume.", _resume_base, 45),
    ScenarioSpec("resume_after_t60", "Crash after transition 60, then resume.", _resume_base, 60),
)

SCENARIOS_BY_NAME = {spec.name: spec for spec in SCENARIOS}


# --- running and normalizing ------------------------------------------------------------------------------------


class _InterruptAfter:
    def __init__(self, target: int) -> None:
        self.target = target
        self.count = 0

    def __call__(self, event) -> None:
        self.count += 1
        if self.count == self.target:
            raise InjectedInterruption(f"interrupted after transition {self.target}: {event.event_type}")


RunOptimizer = Callable[[ScenarioRun], Any]


def execute(spec: ScenarioSpec, ns: str, run_dir: Path, run_optimizer: RunOptimizer) -> dict[str, Any]:
    """Run a scenario (with an optional crash and resume) and return its normalized record."""
    m = Modules.load(ns)
    invocations: list[dict[str, Any]] = []
    if spec.interrupt_after_transition is not None:
        first = spec.build(m, run_dir, _InterruptAfter(spec.interrupt_after_transition))
        invocations.append(_invoke(first, run_optimizer))
    run = spec.build(m, run_dir, None)
    invocations.append(_invoke(run, run_optimizer))
    events = run.store.events()
    return {
        "schema_version": GOLDEN_SCHEMA_VERSION,
        "scenario": spec.name,
        "description": spec.description,
        "invocations": invocations,
        "paid_work": [dict(entry) for entry in run.ledger.entries()],
        "events": [normalize_event(event) for event in events],
    }


def _invoke(run: ScenarioRun, run_optimizer: RunOptimizer) -> dict[str, Any]:
    try:
        result = run_optimizer(run)
    except (Exception, asyncio.CancelledError) as error:  # noqa: BLE001 - the outcome is what we record
        return {"status": "raised", "error_type": type(error).__name__}
    return {
        "status": "completed",
        "result": {
            "run_id": result.run_id,
            "selected_candidate_id": result.selected_candidate_id,
            "development_score": result.development_score,
            "iterations": result.iterations,
        },
    }


def normalize_event(event) -> dict[str, Any]:
    return {
        "sequence": event.sequence,
        "event_type": event.event_type,
        "operation_id": _INVOCATION_IN_OPERATION.sub(r"\1<invocation>\2", event.operation_id),
        "payload": _strip(event.payload),
    }


def _strip(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _strip(item) for key, item in value.items() if key not in VOLATILE_PAYLOAD_KEYS}
    if isinstance(value, (list, tuple)):
        return [_strip(item) for item in value]
    return value
