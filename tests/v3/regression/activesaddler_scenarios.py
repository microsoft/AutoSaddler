"""Deterministic ActiveSaddler scenarios shared by the research-branch golden recorder and the V3 regression tests.

ActiveSaddler was developed on the ``feat/activesaddler`` branch as an adaptive task-selection policy inside the V2
engine. ``record_activesaddler_golden.py`` runs these scenarios with that branch's engine and records the event logs;
``test_v3_activesaddler_matches_research.py`` replays them with V3's ActiveSaddler recipe. Like ``scenarios.py``, each
builder works against one package namespace ("v2" or "v3") and V3 tests only ever pass ``ns="v3"``.

The fake scenario is extended in two test-only ways, as the research branch's own tests did:

* the prompt pack answers the curriculum sessions (``decide_arm``, ``score_arms``, ``extract_patterns``)
  deterministically. It reuses the scenario's ``reflect`` session and replaces its prompt, schema and response;
* the evaluator scopes paid work to the evaluation operation (an arm pull re-evaluates known failure cases by design)
  and lets cases whose IDs start with ``easy-`` succeed without the patch, so some executed cases own no arm.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from scenarios import Modules, ScenarioRun, ScenarioSpec, _settings, _store

GOLDEN_DIR = Path(__file__).parent / "golden_activesaddler"
# The research branch the goldens were recorded from.
REFERENCE = {"branch": "feat/activesaddler", "commit": "30f6e53"}
CURRICULUM_SESSION_KINDS = frozenset({"extract_patterns", "decide_arm", "score_arms"})
SETTINGS: dict[str, Any] = {
    "softmax_temperature": 0.15,
    "min_prob": 0.0,
    "ema_eta": 0.9,
    "pattern_extraction_timeout_seconds": 11,
    "arm_scoring_timeout_seconds": 12,
}


@dataclass(slots=True)
class ActiveSaddlerRun(ScenarioRun):
    """A scenario run plus the ActiveSaddler settings and batch configuration both optimizers use."""

    batch_size: int = 2
    seed: int = 0
    settings: dict[str, Any] = field(default_factory=lambda: dict(SETTINGS))


# --- curriculum-aware fakes ---------------------------------------------------------------------------------------


def _pattern_extraction_schema(schema_version: str, failing_case_ids: Sequence[str]) -> Mapping[str, Any]:
    text = {"type": "string", "minLength": 1}
    return {
        "type": "object",
        "required": ["schema_version", "new_patterns", "tags"],
        "properties": {
            "schema_version": {"const": schema_version},
            "new_patterns": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["key", "label"],
                    "properties": {"key": text, "label": text},
                    "additionalProperties": False,
                },
            },
            "tags": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["case_id", "source", "pattern_refs", "root_cause"],
                    "properties": {
                        "case_id": {"type": "string", "enum": list(dict.fromkeys(failing_case_ids))},
                        "source": {"type": "string", "enum": ["pre_patch", "post_patch"]},
                        "pattern_refs": {"type": "array", "items": text, "minItems": 1, "uniqueItems": True},
                        "root_cause": text,
                    },
                    "additionalProperties": False,
                },
            },
        },
        "additionalProperties": False,
    }


def _arm_decision_schema(schema_version: str) -> Mapping[str, Any]:
    return {
        "type": "object",
        "required": ["schema_version", "action", "rationale"],
        "properties": {
            "schema_version": {"const": schema_version},
            "action": {"type": "string", "enum": ["pull", "draw"]},
            "rationale": {"type": "string", "minLength": 1},
        },
        "additionalProperties": False,
    }


def _arm_scoring_schema(schema_version: str, arm_ids: Sequence[str]) -> Mapping[str, Any]:
    unit = {"type": "number", "minimum": 0, "maximum": 1}
    return {
        "type": "object",
        "required": ["schema_version", "scores"],
        "properties": {
            "schema_version": {"const": schema_version},
            "scores": {
                "type": "array",
                "minItems": len(arm_ids),
                "maxItems": len(arm_ids),
                "items": {
                    "type": "object",
                    "required": ["pattern_id", "severity", "fixability", "breadth", "side_effect", "rationale"],
                    "properties": {
                        "pattern_id": {"type": "string", "enum": list(arm_ids)},
                        "severity": unit,
                        "fixability": unit,
                        "breadth": unit,
                        "side_effect": unit,
                        "rationale": {"type": "string", "minLength": 1},
                    },
                    "additionalProperties": False,
                },
            },
        },
        "additionalProperties": False,
    }


def curriculum_prompt_pack(m: Modules, *, decision: str = "pull", latest_parent: bool = False):
    """The fake pack, answering the curriculum sessions; optionally evolving from the newest accepted candidate."""
    canonical_json = m.domain.canonical_json

    class CurriculumFakePromptPack(m.fake_plugin.FakePromptPack):
        def session(self, kind, context):
            if kind not in CURRICULUM_SESSION_KINDS:
                spec = super().session(kind, context)
                if kind == "evolve" and latest_parent:
                    response = {
                        "schema_version": "autosaddler-evolution/v1",
                        "parent_ids": [context["candidate_ids"][-1]],
                        "component_sources": {},
                        "rationale": "Build on the newest accepted candidate.",
                    }
                    spec = replace(
                        spec,
                        workspace_files={
                            **spec.workspace_files,
                            ".autosaddler/fake_response.json": canonical_json(response) + "\n",
                        },
                    )
                return spec
            base_spec = super().session("reflect", {**context, "train_case_ids": context.get("train_case_ids", [])})
            task_selection = context.get("task_selection") or {}
            if kind == "extract_patterns":
                failures = [
                    (source, str(item["case_id"]))
                    for source, key in (("pre_patch", "pre_patch_failures"), ("post_patch", "post_patch_failures"))
                    for item in context.get(key) or []
                ]
                existing = list(context.get("existing_pattern_ids") or [])
                new_patterns = (
                    [] if existing else [{"key": "incomplete-instruction", "label": "Incomplete instruction"}]
                )
                reference = str(existing[0]) if existing else "incomplete-instruction"
                response = {
                    "schema_version": "autosaddler-fake-pattern-extraction/v1",
                    "new_patterns": new_patterns,
                    "tags": [
                        {
                            "case_id": case_id,
                            "source": source,
                            "pattern_refs": [reference],
                            "root_cause": "The instruction omits the required behavior.",
                        }
                        for source, case_id in failures
                    ],
                }
                schema = _pattern_extraction_schema(
                    "autosaddler-fake-pattern-extraction/v1", [case_id for _, case_id in failures]
                )
            elif kind == "decide_arm":
                draw = decision == "draw_first" and task_selection.get("num_unseen", 0) > 0
                response = {
                    "schema_version": "autosaddler-fake-arm-decision/v1",
                    "action": "draw" if draw else "pull",
                    "rationale": (
                        "Draw while the pool has cases."
                        if draw
                        else "Revisit the known failure pattern before drawing new cases."
                    ),
                }
                schema = _arm_decision_schema("autosaddler-fake-arm-decision/v1")
            else:
                arm_ids = [str(item) for item in task_selection.get("arm_ids") or []]
                response = {
                    "schema_version": "autosaddler-fake-arm-scoring/v1",
                    "scores": [
                        {
                            "pattern_id": arm_id,
                            "severity": 1.0,
                            "fixability": 1.0,
                            "breadth": 0.5,
                            "side_effect": 0.0,
                            "rationale": "The deterministic baseline failure remains fixable.",
                        }
                        for arm_id in arm_ids
                    ],
                }
                schema = _arm_scoring_schema("autosaddler-fake-arm-scoring/v1", arm_ids)
            return replace(
                base_spec,
                kind=kind,
                task_prompt=f"Execute the {kind} phase for this deterministic scenario.",
                output_schema=schema,
                workspace_files={
                    "session_context.json": canonical_json(context) + "\n",
                    ".autosaddler/fake_response.json": canonical_json(response) + "\n",
                },
            )

    return CurriculumFakePromptPack(target_component="instruction", improved_text="improved")


def curriculum_evaluator(m: Modules, scenario, ledger):
    """The fake evaluator with operation-scoped paid work; ``easy-*`` cases succeed without the patch."""
    d = m.domain
    harness_space = scenario.harness_space
    fingerprint = "fake-evaluator/v1:deterministic"

    class CurriculumFakeEvaluator:
        def __init__(self) -> None:
            self.fingerprint = fingerprint

        async def evaluate(self, candidate, cases, context):
            if not cases or any(case.split != context.split for case in cases):
                raise ValueError("Fake evaluator cases must match EvaluationContext.split")
            materialized = harness_space.materialize(candidate, "evaluate")
            try:
                value = json.loads((materialized.root / "candidate.json").read_text(encoding="utf-8"))
            finally:
                materialized.release()
            improved = value.get("instruction") == "improved"
            observations = []
            for case in cases:
                success = improved or case.case_id.startswith("easy-")
                for repetition in range(context.repetitions):
                    cached = context.attempt_sink.completed(
                        candidate_id=candidate.candidate_id, case_id=case.case_id, repetition=repetition
                    )
                    if cached is not None:
                        observations.append(cached)
                        continue
                    attempt_id, attempt_number = context.attempt_sink.start(
                        candidate_id=candidate.candidate_id, case_id=case.case_id, repetition=repetition
                    )
                    ledger.record(
                        "rollout",
                        d.canonical_json(
                            {
                                "evaluation_operation_id": context.operation_id,
                                "candidate_id": candidate.candidate_id,
                                "case_id": case.case_id,
                                "repetition": repetition,
                            }
                        ),
                    )
                    observation = d.Observation.create(
                        candidate_id=candidate.candidate_id,
                        case_id=case.case_id,
                        split=case.split,
                        repetition=repetition,
                        disposition="success" if success else "task_failure",
                        score=1.0 if success else 0.0,
                        evaluator_fingerprint=fingerprint,
                        attempts=attempt_number,
                        cost=d.Cost(rollouts=1),
                        metadata={"evaluator": fingerprint},
                    )
                    context.attempt_sink.complete(attempt_id, observation, d.Cost(rollouts=1))
                    observations.append(observation)
            evaluation_id = d.sha256_digest(context.operation_id)
            prefix = {"train": "evaluations", "development": "quarantine/dev", "test": "post_optimization/test"}
            return d.Evaluation(
                evaluation_id=evaluation_id,
                candidate_id=candidate.candidate_id,
                split=context.split,
                purpose=context.purpose,
                iteration=context.iteration,
                requested_case_ids=tuple(case.case_id for case in cases),
                observations=tuple(observations),
                artifact_dir=d.ArtifactRef(
                    uri=f"{prefix[context.split]}/{evaluation_id.removeprefix('sha256:')}",
                    kind="evaluation-directory",
                ),
            )

    return CurriculumFakeEvaluator()


def _failing_provider(m: Modules, delegate, *kinds: str):
    class FailingKindsProvider:
        async def run(self, request):
            if request.spec.kind in kinds:
                return m.models.SessionResult(
                    status="failed",
                    structured_output=None,
                    raw_response="",
                    tool_calls=(),
                    usage=(),
                    cost=m.domain.Cost(sessions=1),
                    error=f"persistent {request.spec.kind} failure",
                )
            return await delegate.run(request)

    return FailingKindsProvider()


# --- building a run -------------------------------------------------------------------------------------------------


def _policies(m: Modules, ns: str, run: ActiveSaddlerRun, *, max_iterations: int, max_rollouts: int):
    p = m.policies
    if ns == "v2":
        curriculum = importlib.import_module("autosaddler.v2.core.curriculum")
        task_selection = curriculum.activesaddler_task_selection(
            batch_size=run.batch_size, seed=run.seed, settings=run.settings
        )
    else:
        task_selection = p.EpochShuffledTaskSelectionPolicy(batch_size=run.batch_size, seed=run.seed)
    # V2 calls the gate and the final selection "acceptance" and "ranking"; the policies are the same.
    gate_key, final_key = ("acceptance", "ranking") if ns == "v2" else ("gate", "final_selection")
    return p.PolicyBundle(
        task_selection=task_selection,
        development=p.FullOnAcceptDevelopment(),
        budget=p.BudgetPolicy(max_rollouts=max_rollouts, max_iterations=max_iterations),
        **{gate_key: p.MatchedValidStrictImprovement(), final_key: p.MeanDevelopmentRanking()},
    )


def _run(
    m: Modules,
    run_dir: Path,
    run_id: str,
    hook,
    *,
    train: Sequence[str] = ("train-a", "train-b", "train-c", "train-d"),
    dev: Sequence[str] = ("dev-a", "dev-b"),
    max_iterations: int = 2,
    max_rollouts: int = 100,
    decision: str = "pull",
    latest_parent: bool = False,
    failing_kinds: Sequence[str] = (),
) -> ActiveSaddlerRun:
    ns = m.domain.__name__.split(".")[1]
    store = _store(m, run_dir, run_id, hook)
    ledger = m.fake_provider.PaidWorkLedger(run_dir / "audit/fake_paid_work.jsonl")
    scenario = m.fake_plugin.build_fake_components(
        settings=_settings(m, train=train, dev=dev), run_dir=run_dir, store=store, ledger=ledger
    )
    scenario = replace(
        scenario,
        prompt_pack=curriculum_prompt_pack(m, decision=decision, latest_parent=latest_parent),
        evaluator=curriculum_evaluator(m, scenario, ledger),
    )
    provider = m.fake_provider.FakeAgentProvider(ledger)
    if failing_kinds:
        provider = _failing_provider(m, provider, *failing_kinds)
    run = ActiveSaddlerRun(store=store, scenario=scenario, provider=provider, policies=None, ledger=ledger)
    run.policies = _policies(m, ns, run, max_iterations=max_iterations, max_rollouts=max_rollouts)
    run.engine_options = {
        "diagnosis_patch_timeout_seconds": 10,
        "selection_timeout_seconds": 10,
        "reflection_timeout_seconds": 10,
        "session_retries": 0,
    }
    return run


# --- scenarios ------------------------------------------------------------------------------------------------------


def draw_then_pull(m, run_dir, hook):
    return _run(m, run_dir, "as-draw-then-pull", hook)


def draw_first_epochs(m, run_dir, hook):
    return _run(
        m,
        run_dir,
        "as-draw-first",
        hook,
        train=("train-a", "train-b", "easy-c", "easy-d"),
        dev=("dev-a",),
        max_iterations=5,
        decision="draw_first",
    )


def all_pass_pull(m, run_dir, hook):
    return _run(m, run_dir, "as-all-pass-pull", hook, dev=("dev-a",), latest_parent=True)


def decide_arm_exhausted(m, run_dir, hook):
    return _run(m, run_dir, "as-decide-arm-failure", hook, dev=("dev-a",), failing_kinds=("decide_arm",))


def extract_patterns_exhausted(m, run_dir, hook):
    return _run(m, run_dir, "as-extraction-failure", hook, dev=("dev-a",), failing_kinds=("extract_patterns",))


def score_arms_exhausted(m, run_dir, hook):
    return _run(m, run_dir, "as-scoring-failure", hook, dev=("dev-a",), failing_kinds=("score_arms",))


def _resume(m, run_dir, hook):
    return _run(m, run_dir, "as-resume", hook, max_iterations=3)


SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        "draw_then_pull",
        "Cold-start draw, pattern extraction after reflection, then decide_arm pull with score_arms.",
        draw_then_pull,
    ),
    ScenarioSpec(
        "draw_first_epochs",
        "The agent draws until the pool is exhausted, pulls the only arm, then a new draw epoch reopens arm-free cases.",
        draw_first_epochs,
    ),
    ScenarioSpec(
        "all_pass_pull",
        "An arm pull on an already fixed harness passes every task and records inactive observations.",
        all_pass_pull,
    ),
    ScenarioSpec("decide_arm_exhausted", "The arm decision session fails; the curriculum pulls.", decide_arm_exhausted),
    ScenarioSpec(
        "extract_patterns_exhausted",
        "Pattern extraction fails; the work is abandoned and the next iteration draws again.",
        extract_patterns_exhausted,
    ),
    ScenarioSpec("score_arms_exhausted", "Arm scoring fails; the run fails.", score_arms_exhausted),
    ScenarioSpec(
        "resume_after_t57", "Crash after transition 57 (inside the first extraction), then resume.", _resume, 57
    ),
    ScenarioSpec("resume_after_t75", "Crash after transition 75 (inside the arm selection), then resume.", _resume, 75),
    ScenarioSpec(
        "resume_after_t110", "Crash after transition 110 (in the third iteration), then resume.", _resume, 110
    ),
)

SCENARIOS_BY_NAME = {spec.name: spec for spec in SCENARIOS}
