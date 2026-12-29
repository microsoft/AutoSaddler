"""ActiveSaddler as a V3 recipe: the curriculum chooses each batch after the working harness is chosen.

``tests/v3/regression/test_v3_activesaddler_matches_research.py`` shows the recipe decides as the research branch
does. These tests cover what the regression scenarios do not: the recipe's intentional changes (the failure rule and
the reflection's curriculum context), the benchmark-agnostic prompt overlay, configuration, and the no-selection exit.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "regression"))

from activesaddler_scenarios import curriculum_evaluator  # noqa: E402
from scenarios import Modules  # noqa: E402

from autosaddler.v3.config.registry import build_runtime  # noqa: E402
from autosaddler.v3.core.domain import Cost, Evaluation, Observation, canonical_json  # noqa: E402
from autosaddler.v3.core.policies import (  # noqa: E402
    BudgetPolicy,
    EpochShuffledTaskSelectionPolicy,
    FixedTaskSelectionPolicy,
    FullOnAcceptDevelopment,
    MatchedValidStrictImprovement,
    MeanDevelopmentRanking,
    PolicyBundle,
)
from autosaddler.v3.methods.activesaddler import activesaddler_recipe  # noqa: E402
from autosaddler.v3.methods.activesaddler.curriculum import (  # noqa: E402
    CURRICULUM_NAMESPACE,
    ActiveSaddlerCurriculum,
    failed_cases,
)
from autosaddler.v3.methods.activesaddler.prompts import CURRICULUM_ROOT  # noqa: E402
from autosaddler.v3.methods.activesaddler.steps import IterationFeedback, NoSelection  # noqa: E402
from autosaddler.v3.orchestrator import Orchestrator  # noqa: E402
from autosaddler.v3.prompting.models import SessionResult, Usage  # noqa: E402
from autosaddler.v3.providers.fake import FakeAgentProvider  # noqa: E402

V3_ROOT = Path(__file__).parents[3] / "src/autosaddler/v3"
REPO_ROOT = Path(__file__).parents[3]
SETTINGS = {
    "softmax_temperature": 0.15,
    "min_prob": 0.0,
    "ema_eta": 0.9,
    "pattern_extraction_timeout_seconds": 11,
    "arm_scoring_timeout_seconds": 12,
}


def _policies(task_selection=None) -> PolicyBundle:
    return PolicyBundle(
        task_selection=task_selection or EpochShuffledTaskSelectionPolicy(batch_size=2, seed=0),
        gate=MatchedValidStrictImprovement(),
        development=FullOnAcceptDevelopment(),
        final_selection=MeanDevelopmentRanking(),
        budget=BudgetPolicy(max_rollouts=100, max_iterations=2),
    )


def _config(tmp_path: Path, *, max_iterations: int = 2, **settings) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    value = yaml.safe_load((REPO_ROOT / "configs/v3/local_template.yaml").read_text())
    value["method"] = {"type": "activesaddler", "settings": {**SETTINGS, **settings}}
    value["scenario"]["settings"]["train_case_ids"] = ["train-a", "train-b", "train-c", "train-d"]
    value["optimization"]["task_selection"] = {"type": "epoch_shuffled", "batch_size": 2, "seed": 0}
    value["optimization"]["budget"]["max_iterations"] = max_iterations
    value["optimization"]["session_retries"] = 0
    value["storage"]["run_root"] = str(tmp_path / "runs")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


class CurriculumAnswers:
    """The fake provider, answering the curriculum sessions from their output schemas and contexts."""

    def __init__(self, delegate: FakeAgentProvider) -> None:
        self.delegate = delegate

    async def run(self, request):
        kind = request.spec.kind
        if kind not in {"decide_arm", "score_arms", "extract_patterns"}:
            return await self.delegate.run(request)
        properties = request.spec.output_schema["properties"]
        version = properties["schema_version"]["const"]
        context = json.loads(request.spec.workspace_files["session_context.json"])
        if kind == "decide_arm":
            response = {"schema_version": version, "action": "pull", "rationale": "Revisit the known pattern."}
        elif kind == "score_arms":
            arm_ids = properties["scores"]["items"]["properties"]["pattern_id"]["enum"]
            response = {
                "schema_version": version,
                "scores": [
                    {
                        "pattern_id": arm_id,
                        "severity": 1.0,
                        "fixability": 1.0,
                        "breadth": 0.5,
                        "side_effect": 0.0,
                        "rationale": "Still fixable.",
                    }
                    for arm_id in arm_ids
                ],
            }
        else:
            existing = context.get("existing_pattern_ids") or []
            reference = existing[0] if existing else "incomplete-instruction"
            response = {
                "schema_version": version,
                "new_patterns": [] if existing else [{"key": reference, "label": "Incomplete instruction"}],
                "tags": [
                    {
                        "case_id": item["case_id"],
                        "source": source,
                        "pattern_refs": [reference],
                        "root_cause": "The instruction omits the required behavior.",
                    }
                    for source in ("pre_patch", "post_patch")
                    for item in context.get(f"{source}_failures") or []
                ],
            }
        usage = Usage(input_tokens=5, output_tokens=3, model="fake-deterministic-v1")
        self.delegate.ledger.record("session", request.operation_id)
        return SessionResult(
            status="completed",
            structured_output=response,
            raw_response=canonical_json(response),
            tool_calls=(),
            usage=(usage,),
            cost=Cost(sessions=1, input_tokens=5, output_tokens=3),
        )


def _scenario(runtime):
    """The fake scenario, scoping paid work to the evaluation: an arm pull re-evaluates known failures by design."""
    return dataclasses.replace(
        runtime.scenario, evaluator=curriculum_evaluator(Modules.load("v3"), runtime.scenario, runtime.ledger)
    )


def _run(tmp_path: Path, run_id: str = "activesaddler", **settings):
    runtime = build_runtime(_config(tmp_path, **settings), run_id=run_id)
    orchestrator = Orchestrator(
        store=runtime.store,
        scenario=_scenario(runtime),
        provider=CurriculumAnswers(FakeAgentProvider(runtime.ledger)),
        recipe=runtime.recipe,
        budget=runtime.policies.budget,
        session_timeouts={"evolve": 30, "select": 30, "diagnose_patch": 30, "reflect": 30},
        session_retries=0,
    )
    result = orchestrator.run()
    return runtime, result


def _spec(store, logical_suffix: str) -> dict:
    started = next(
        event
        for event in store.events_of_type("SessionStarted")
        if str(event.payload["logical_operation_id"]).endswith(logical_suffix)
    )
    return store.read_json(started.payload["request"]["uri"])["spec"]


def _curriculum_changes(store) -> list[str]:
    return [
        str(event.payload["change"])
        for event in store.events_of_type("ExtensionStateChanged")
        if event.payload.get("namespace") == CURRICULUM_NAMESPACE
    ]


# --- the recipe -----------------------------------------------------------------------------------------------------


def test_recipe_chooses_the_harness_then_the_curriculum_batch() -> None:
    description = activesaddler_recipe(_policies(), settings=SETTINGS).describe()

    assert description["method"] == "activesaddler"
    assert description["iteration"][:2] == [
        {"role": "working_harness", "component": "agent_parent_selection"},
        {"role": "training_tasks", "component": "curriculum_batch"},
    ]
    assert description["state"] == ["accepted_pool", "reflection", "curriculum_updates"]
    assert description["session_kinds"] == ["decide_arm", "extract_patterns", "score_arms"]
    assert description["prompt_overlay"] == "failure_pattern_curriculum"
    assert description["parameters"]["failure_rule"] == "mean_score_below_half"
    assert description["parameters"]["reflection_context"] is True


def test_recipe_requires_epoch_shuffled_task_selection() -> None:
    with pytest.raises(ValueError, match="epoch_shuffled"):
        activesaddler_recipe(_policies(FixedTaskSelectionPolicy(batch_size=2)), settings=SETTINGS)


def test_curriculum_kinds_take_their_timeouts_from_the_settings() -> None:
    recipe = activesaddler_recipe(_policies(), settings=SETTINGS)
    assert dict(recipe.session_timeouts) == {"extract_patterns": 11, "decide_arm": 12, "score_arms": 12}


# --- end to end through the prompt overlay --------------------------------------------------------------------------


def test_default_recipe_runs_the_curriculum_through_the_prompt_overlay(tmp_path: Path) -> None:
    runtime, result = _run(tmp_path)
    store = runtime.store

    assert _curriculum_changes(store) == [
        "arm_decision",
        "patterns_extracted",
        "observations_recorded",
        "arm_decision",
        "arm_scores",
        "patterns_extracted",
        "observations_recorded",
    ]
    outcomes = [event.payload["outcome"] for event in store.events_of_type("IterationCompleted")]
    assert outcomes == ["accepted", "accepted"]
    assert result.selected_candidate_id in {
        event.payload["candidate_id"] for event in store.events_of_type("EvolutionRecorded")
    }

    # Choosing the working harness: curriculum system context and evolve context, but no pattern registry.
    evolve = _spec(store, ":iteration:0:evolve")
    assert "ActiveSaddler" in evolve["system_context"]
    evolve_context_asset = (V3_ROOT / "methods/activesaddler/assets/prompts/evolve-context.md").read_text()
    assert evolve["task_prompt"].endswith(evolve_context_asset)
    assert not any(path.startswith(CURRICULUM_ROOT + "/patterns") for path in evolve["workspace_files"])
    evolve_context = json.loads(evolve["workspace_files"]["session_context.json"])
    assert evolve_context["train_case_ids"] == []
    assert evolve_context["task_selection"]["prompt_overlay"] == "failure_pattern_curriculum"

    # Pattern extraction: derived from the benchmark's reflect session, with the evidence before and after the patch.
    extract = _spec(store, ":extract_patterns")
    assert extract["kind"] == "extract_patterns"
    assert set(extract["skills"]) >= {"symptom-extract", "symptom-normalize"}
    assert ".autosaddler/training_evidence_before.json" in extract["workspace_files"]
    assert ".autosaddler/training_evidence_after.json" in extract["workspace_files"]
    # The fake benchmark supplies no contracts of its own: the generic contract and schema version.
    assert extract["task_prompt"].endswith(
        (V3_ROOT / "methods/activesaddler/assets/prompts/extract-patterns-contract.md").read_text()
    )
    assert extract["output_schema"]["properties"]["schema_version"]["const"] == "autosaddler-pattern-extraction/v1"

    # Arm selection and diagnosis see the pattern registry.
    decide = _spec(store, ":iteration:1:decide-arm")
    patterns = json.loads(decide["workspace_files"][f"{CURRICULUM_ROOT}/patterns.json"])
    assert [item["label"] for item in patterns["patterns"]] == ["Incomplete instruction"]
    score = _spec(store, ":iteration:1:score-arms")
    assert "progress-scoring" in score["skills"]

    # Projections: the curriculum gets its own strategy file.
    projection = json.loads((store.run_dir / "strategy/curriculum.json").read_text())
    assert projection["namespace"] == CURRICULUM_NAMESPACE
    assert len(projection["changes"]) == 7
    assert store.read_json("resolved/schemas/session_outputs.json")["kinds"][-3:] == [
        "decide_arm",
        "extract_patterns",
        "score_arms",
    ]
    # The curriculum's prompt sources, as the research branch recorded them.
    assets = store.read_json("resolved/prompts/curriculum/assets.json")
    assert assets["plugin"] == "fake"
    assert "shared/curriculum_methodology/system/curriculum-system.md" in {item["source"] for item in assets["assets"]}


def test_a_runtime_scenario_gets_the_curriculum_prompts_once(tmp_path: Path) -> None:
    """The runtime's components are the run's, already wrapped: an orchestrator given them does not wrap them again."""
    from autosaddler.v3.methods.activesaddler.prompts import CurriculumPromptPack
    from autosaddler.v3.plugins.fake import FakePromptPack

    runtime = build_runtime(_config(tmp_path), run_id="activesaddler")
    orchestrator = Orchestrator(
        store=runtime.store,
        scenario=_scenario(runtime),
        provider=CurriculumAnswers(FakeAgentProvider(runtime.ledger)),
        recipe=runtime.recipe,
        budget=runtime.policies.budget,
        session_timeouts={"evolve": 30, "select": 30, "diagnose_patch": 30, "reflect": 30},
    )

    assert runtime.scenario.method == "activesaddler"
    pack = orchestrator.services.scenario.prompt_pack
    assert isinstance(pack, CurriculumPromptPack) and isinstance(pack.base, FakePromptPack)


def test_reflection_sees_how_the_batch_was_chosen(tmp_path: Path) -> None:
    runtime, _ = _run(tmp_path)
    reflect = _spec(runtime.store, ":reflect")

    context = json.loads(reflect["workspace_files"]["session_context.json"])
    assert context["task_selection"]["prompt_overlay"] == "failure_pattern_curriculum"
    assert context["task_selection"]["sampling_action"] == "unseen_draw"
    assert context["task_selection"]["arm_decision"]["action"] == "unseen_draw"
    assert "Reflection Under ActiveSaddler" in reflect["task_prompt"]
    assert f"{CURRICULUM_ROOT}/manifest.json" in reflect["workspace_files"]


def test_reflection_sees_the_pulled_arm_as_the_batch_record_shows_it(tmp_path: Path) -> None:
    runtime, _ = _run(tmp_path)
    store = runtime.store
    reflections = [
        json.loads(store.read_json(event.payload["request"]["uri"])["spec"]["workspace_files"]["session_context.json"])
        for event in store.events_of_type("SessionStarted")
        if str(event.payload["logical_operation_id"]).endswith(":reflect")
    ]
    pull = next(item for item in reflections if item["task_selection"]["sampling_action"] == "arm_pull")
    batch = next(
        event.payload
        for event in store.events_of_type("BatchSampled")
        if event.payload["iteration"] == pull["iteration"]
    )
    arm = next(item for item in batch["provenance"]["arms"] if item["selected"])

    assert pull["task_selection"]["pulled_arm"] == {
        "pattern_id": arm["pattern_id"],
        "label": arm["label"],
        "case_ids": arm["case_ids"],
    }


def test_reflection_context_can_be_turned_off(tmp_path: Path) -> None:
    runtime, _ = _run(tmp_path, reflection_context=False)
    reflect = _spec(runtime.store, ":reflect")

    context = json.loads(reflect["workspace_files"]["session_context.json"])
    assert "task_selection" not in context
    assert "Reflection Under ActiveSaddler" not in reflect["task_prompt"]


def test_resume_reaches_the_same_curriculum_state(tmp_path: Path) -> None:
    complete, _ = _run(tmp_path / "complete")
    config = _config(tmp_path / "crash")
    crash_at = 60

    def crash(event) -> None:
        if event.sequence == crash_at:
            raise KeyboardInterrupt

    runtime = build_runtime(config, run_id="activesaddler", transition_hook=crash)
    provider = CurriculumAnswers(FakeAgentProvider(runtime.ledger))
    options = {
        "session_timeouts": {"evolve": 30, "select": 30, "diagnose_patch": 30, "reflect": 30},
        "session_retries": 0,
    }
    with pytest.raises(KeyboardInterrupt):
        Orchestrator(
            store=runtime.store,
            scenario=_scenario(runtime),
            provider=provider,
            recipe=runtime.recipe,
            budget=runtime.policies.budget,
            **options,
        ).run()
    resumed = build_runtime(config, run_id="activesaddler")
    Orchestrator(
        store=resumed.store,
        scenario=_scenario(resumed),
        provider=CurriculumAnswers(FakeAgentProvider(resumed.ledger)),
        recipe=resumed.recipe,
        budget=resumed.policies.budget,
        **options,
    ).run()

    def changes(store):
        return [
            {key: value for key, value in event.payload.items()}
            for event in store.events_of_type("ExtensionStateChanged")
            if event.payload.get("namespace") == CURRICULUM_NAMESPACE
        ]

    assert changes(resumed.store) == changes(complete.store)


_RESUME_OPTIONS = {
    "session_timeouts": {"evolve": 30, "select": 30, "diagnose_patch": 30, "reflect": 30},
    "session_retries": 0,
}
_RUN_LIFECYCLE = {"RunStarted", "RunResumed", "RunInterrupted", "RunFailed"}


def _crash_then_resume(config: Path, crash_at: int):
    def crash(event) -> None:
        if event.sequence == crash_at:
            raise KeyboardInterrupt

    runtime = build_runtime(config, run_id="activesaddler", transition_hook=crash)
    with pytest.raises(KeyboardInterrupt):
        Orchestrator(
            store=runtime.store,
            scenario=_scenario(runtime),
            provider=CurriculumAnswers(FakeAgentProvider(runtime.ledger)),
            recipe=runtime.recipe,
            budget=runtime.policies.budget,
            **_RESUME_OPTIONS,
        ).run()
    resumed = build_runtime(config, run_id="activesaddler")
    Orchestrator(
        store=resumed.store,
        scenario=_scenario(resumed),
        provider=CurriculumAnswers(FakeAgentProvider(resumed.ledger)),
        recipe=resumed.recipe,
        budget=resumed.policies.budget,
        **_RESUME_OPTIONS,
    ).run()
    return resumed


def _comparable_log(store) -> list[tuple[str, str, str]]:
    """The event log without run lifecycle events and the values that depend on the process invocation."""
    volatile = {"wall_seconds", "run_invocation_id"}
    return [
        (
            event.event_type,
            event.operation_id.split(":run:")[0],
            canonical_json({key: value for key, value in event.payload.items() if key not in volatile}),
        )
        for event in store.events()
        if event.event_type not in _RUN_LIFECYCLE
    ]


def _first_sequence(store, predicate) -> int:
    return next(event.sequence for event in store.events() if predicate(event))


_CRASH_POINTS = {
    # Between the reflection's lessons and the extraction it schedules (the lessons hook has not run).
    "lessons_recorded": lambda event: (
        event.event_type == "ExtensionStateChanged" and event.payload.get("namespace") == "autosaddler.lessons"
    ),
    # After the lessons hook scheduled the extraction and before the reflection completes: the hook runs again.
    "extraction_scheduled": lambda event: (
        event.event_type == "DeferredWorkScheduled" and event.payload.get("session_kind") == "extract_patterns"
    ),
    # After the extraction recorded its patterns and before its observations: the extraction runs again.
    "patterns_recorded": lambda event: (
        event.event_type == "ExtensionStateChanged" and event.payload.get("change") == "patterns_extracted"
    ),
}


def test_a_resumed_curriculum_change_must_have_the_payload_it_was_recorded_with(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from autosaddler.v3.methods.activesaddler.components import _record_changes
    from autosaddler.v3.storage.local import LocalRunStore

    store = LocalRunStore(run_dir=tmp_path / "run", run_id="run")
    services = SimpleNamespace(store=store, op=lambda *parts: ":".join(map(str, ("run", *parts))))
    _record_changes(services, ("extract", 0), [{"arm": "a", "observation": 1.0}])
    # The same change again (a resume) records nothing new; a different one is not silently dropped.
    _record_changes(services, ("extract", 0), [{"arm": "a", "observation": 1.0}])
    assert len(store.events_of_type("ExtensionStateChanged")) == 1
    with pytest.raises(RuntimeError, match="Idempotency conflict"):
        _record_changes(services, ("extract", 0), [{"arm": "a", "observation": 0.0}])


@pytest.mark.parametrize("point", sorted(_CRASH_POINTS))
def test_a_run_stopped_around_pattern_extraction_resumes_to_the_same_log(
    tmp_path: Path, point: str, monkeypatch
) -> None:
    complete, _ = _run(tmp_path / "complete")
    crash_at = _first_sequence(complete.store, _CRASH_POINTS[point])

    from autosaddler.v3.methods.activesaddler.prompts import CurriculumPromptPack

    rendered: list = []
    session = CurriculumPromptPack.session

    def recording(self, kind, context):
        spec = session(self, kind, context)
        if kind == "extract_patterns":
            rendered.append(spec)
        return spec

    monkeypatch.setattr(CurriculumPromptPack, "session", recording)
    resumed = _crash_then_resume(_config(tmp_path / "crash"), crash_at)

    assert _comparable_log(resumed.store) == _comparable_log(complete.store)
    # Every extraction session, rendered again on resume, is the session the run first asked for: the curriculum
    # files do not include the patterns the extraction itself recorded.
    from autosaddler.v3.core.serde import record

    recorded = {
        started.payload["iteration"]: resumed.store.read_json(started.payload["request"]["uri"])["spec"]
        for started in resumed.store.events_of_type("SessionStarted")
        if str(started.payload["logical_operation_id"]).endswith(":extract_patterns")
    }
    assert rendered
    for spec in rendered:
        iteration = json.loads(spec.workspace_files["session_context.json"])["iteration"]
        assert json.loads(canonical_json(record(spec))) == recorded[iteration]


class FailingReflections(CurriculumAnswers):
    """The curriculum answers, with every reflection session failing."""

    async def run(self, request):
        if request.spec.kind == "reflect":
            raise RuntimeError("reflection provider outage")
        return await super().run(request)


def _run_without_reflections(tmp_path: Path, transition_hook=None):
    runtime = build_runtime(_config(tmp_path), run_id="activesaddler", transition_hook=transition_hook)
    Orchestrator(
        store=runtime.store,
        scenario=_scenario(runtime),
        provider=FailingReflections(FakeAgentProvider(runtime.ledger)),
        recipe=runtime.recipe,
        budget=runtime.policies.budget,
        **_RESUME_OPTIONS,
    ).run()
    return runtime


def test_an_abandoned_reflection_still_extracts_the_iterations_patterns(tmp_path: Path) -> None:
    runtime = _run_without_reflections(tmp_path / "abandoned")
    store = runtime.store
    complete, _ = _run(tmp_path / "complete")

    abandoned = store.events_of_type("DeferredWorkAbandoned")
    assert len(abandoned) == 2 and store.events_of_type("SessionFailed")
    assert not [event for event in store.events_of_type("ExtensionStateChanged") if "lessons" in event.operation_id]
    # Each iteration's extraction is scheduled as after a reflection, without lessons, and the curriculum records
    # the same patterns and arm observations as with the reflections.
    extractions = [
        event.payload
        for event in store.events_of_type("DeferredWorkScheduled")
        if event.payload["session_kind"] == "extract_patterns"
    ]
    assert [payload["owning_iteration"] for payload in extractions] == [0, 1]
    assert all(payload["task_selection"]["lessons"] == [] for payload in extractions)
    assert _curriculum_changes(store) == _curriculum_changes(complete.store)
    assert [
        (event.payload["iteration"], event.payload.get("observations"))
        for event in store.events_of_type("ExtensionStateChanged")
        if event.payload.get("change") == "observations_recorded"
    ] == [
        (event.payload["iteration"], event.payload.get("observations"))
        for event in complete.store.events_of_type("ExtensionStateChanged")
        if event.payload.get("change") == "observations_recorded"
    ]


def test_a_run_stopped_before_an_abandoned_reflection_is_recorded_resumes_to_the_same_log(tmp_path: Path) -> None:
    complete = _run_without_reflections(tmp_path / "complete")
    crash_at = _first_sequence(complete.store, _CRASH_POINTS["extraction_scheduled"])

    def crash(event) -> None:
        if event.sequence == crash_at:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _run_without_reflections(tmp_path / "crash", transition_hook=crash)
    resumed = _run_without_reflections(tmp_path / "crash")

    # A session whose retries were exhausted before the stop reports "session retry budget exhausted" on resume
    # rather than its last error (SessionRunner); the abandonment's reason is the only difference.
    def without_abandon_reason(store) -> list[tuple[str, str, str]]:
        return [
            (event_type, operation, canonical_json({**json.loads(payload), "reason": None}))
            if event_type == "DeferredWorkAbandoned"
            else (event_type, operation, payload)
            for event_type, operation, payload in _comparable_log(store)
        ]

    assert without_abandon_reason(resumed.store) == without_abandon_reason(complete.store)
    assert [event.payload["reason"] for event in resumed.store.events_of_type("DeferredWorkAbandoned")][0].endswith(
        "session retry budget exhausted"
    )


# --- the failure rule (intentional change I-01) ---------------------------------------------------------------------


def _evaluation(scores: dict[str, list[float]]) -> Evaluation:
    from autosaddler.v3.core.domain import ArtifactRef

    observations = tuple(
        Observation.create(
            candidate_id="sha256:" + "0" * 64,
            case_id=case_id,
            split="train",
            repetition=repetition,
            disposition="success" if score == 1.0 else "task_failure",
            score=score,
            evaluator_fingerprint="test",
            attempts=1,
            cost=Cost(rollouts=1),
            metadata={},
        )
        for case_id, values in scores.items()
        for repetition, score in enumerate(values)
    )
    return Evaluation(
        evaluation_id="sha256:" + "1" * 64,
        candidate_id="sha256:" + "0" * 64,
        split="train",
        purpose="train_before",
        iteration=0,
        requested_case_ids=tuple(scores),
        observations=observations,
        artifact_dir=ArtifactRef(uri="evaluations/x", kind="evaluation-directory"),
    )


def test_any_unsuccessful_repetition_fails_a_case() -> None:
    # Two of three repetitions succeed: the mean is above 0.5, but one repetition failed.
    evaluation = _evaluation({"mixed": [1.0, 1.0, 0.0], "passing": [1.0, 1.0, 1.0], "failing": [0.0, 0.0, 1.0]})

    assert failed_cases(evaluation, "any_unsuccessful") == {"mixed", "failing"}
    assert failed_cases(evaluation, "mean_score_below_half") == {"failing"}
    with pytest.raises(ValueError, match="Unknown failure rule"):
        failed_cases(evaluation, "median")


def test_pattern_extraction_includes_cases_with_any_failed_repetition() -> None:
    from autosaddler.v3.core.events import RunEvent
    from autosaddler.v3.core.serde import record

    before = _evaluation({"mixed": [1.0, 1.0, 0.0], "passing": [1.0, 1.0, 1.0]})
    after = _evaluation({"mixed": [1.0, 1.0, 1.0], "passing": [1.0, 1.0, 1.0]})
    after = Evaluation(
        **{**{field: getattr(after, field) for field in after.__slots__}, "evaluation_id": "sha256:" + "2" * 64}
    )
    events = tuple(
        RunEvent.create(
            sequence=index + 1,
            run_id="run",
            event_type="EvaluationCompleted",
            operation_id=f"run:evaluation:{index}",
            payload={"evaluation": record(evaluation)},
        )
        for index, evaluation in enumerate((before, after))
    )
    feedback = IterationFeedback(
        iteration=0,
        outcome="accepted",
        case_ids=("mixed", "passing"),
        working_parent_id="sha256:" + "0" * 64,
        child_id="sha256:" + "3" * 64,
        train_before_evaluation_id=before.evaluation_id,
        train_after_evaluation_id=after.evaluation_id,
        train_before_case_scores={"mixed": 2 / 3, "passing": 1.0},
        train_after_case_scores={"mixed": 1.0, "passing": 1.0},
        train_before_evidence=None,
        train_after_evidence=None,
        diagnosis="",
    )

    def curriculum(rule: str) -> ActiveSaddlerCurriculum:
        return ActiveSaddlerCurriculum(
            batch_size=2, seed=0, failure_rule=rule, **{key: float(value) for key, value in SETTINGS.items()}
        )

    request = curriculum("any_unsuccessful").after_reflection(events, feedback, [])
    assert request is not None
    assert request.payload["pre_patch_failures"] == [
        {"case_id": "mixed", "train_before_score": 2 / 3, "train_after_score": 1.0, "status": "fixed"}
    ]
    assert curriculum("mean_score_below_half").after_reflection(events, feedback, []) is None


def test_the_curriculum_files_judge_split_repetitions_by_the_failure_rule(tmp_path: Path) -> None:
    """The per-case outcomes the curriculum shows come from the recorded evaluations under the configured rule."""
    from autosaddler.v3.core.serde import record
    from autosaddler.v3.methods.activesaddler.prompts import CurriculumPromptOverlay
    from autosaddler.v3.storage.local import LocalRunStore

    def with_id(evaluation: Evaluation, digit: str) -> Evaluation:
        values = {field: getattr(evaluation, field) for field in evaluation.__slots__}
        return Evaluation(**{**values, "evaluation_id": "sha256:" + digit * 64})

    # Two of three repetitions agree with the mean; one does not.
    before = with_id(_evaluation({"mixed": [1.0, 1.0, 0.0], "steady": [1.0, 1.0, 1.0]}), "4")
    after = with_id(_evaluation({"mixed": [1.0, 1.0, 1.0], "steady": [1.0, 0.0, 1.0]}), "5")
    payloads = [
        ("EvaluationCompleted", {"evaluation": record(before)}),
        ("EvaluationCompleted", {"evaluation": record(after)}),
        ("BatchSampled", {"iteration": 0, "case_ids": ["mixed", "steady"], "provenance": {"action": "unseen_draw"}}),
        (
            "DeferredWorkScheduled",
            {
                "owning_iteration": 0,
                "session_kind": "reflect",
                "candidate_id": "sha256:" + "3" * 64,
                "train_before_case_scores": {"mixed": 2 / 3, "steady": 1.0},
                "train_after_case_scores": {"mixed": 1.0, "steady": 2 / 3},
                "task_selection_feedback": {
                    "train_before_evaluation_id": before.evaluation_id,
                    "train_after_evaluation_id": after.evaluation_id,
                },
            },
        ),
        ("IterationCompleted", {"iteration": 0, "outcome": "accepted"}),
    ]
    store = LocalRunStore(run_dir=tmp_path / "run", run_id="run")
    for index, (event_type, payload) in enumerate(payloads):
        store.append(event_type, f"run:{index}", payload)
    context = {"task_selection": {"ema_eta": 0.9}}

    def statuses(rule: str) -> dict[str, str]:
        # Through the overlay the recipe configures, as a reflection session renders the files.
        files = CurriculumPromptOverlay(failure_rule=rule).wrap(None, store)._bundle("reflect", context)
        cases = json.loads(files[f"{CURRICULUM_ROOT}/cases.json"])["case_history_paths"]
        return {case_id: json.loads(files[path])["evaluations"][0]["status"] for case_id, path in sorted(cases.items())}

    assert statuses("any_unsuccessful") == {"mixed": "fixed", "steady": "regressed"}
    assert statuses("mean_score_below_half") == {"mixed": "still_passing", "steady": "still_passing"}


# --- no selectable cases --------------------------------------------------------------------------------------------


def test_no_selectable_cases_ends_the_iteration_with_the_selected_parent(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        ActiveSaddlerCurriculum,
        "next_selection_step",
        lambda self, events, request: NoSelection(reason="Nothing left to select."),
    )
    runtime, _ = _run(tmp_path)

    completed = runtime.store.events_of_type("IterationCompleted")
    assert [event.payload["outcome"] for event in completed] == ["no_selectable_cases", "no_selectable_cases"]
    assert completed[0].payload["no_selection_reason"] == "Nothing left to select."
    assert completed[0].payload["accepted"] is False
    assert runtime.store.events_of_type("BatchSampled") == ()


# --- configuration --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"unknown": 1}, "extra=\\['unknown'\\]"),
        ({"failure_rule": "median"}, "failure_rule must be one of"),
        ({"reflection_context": "yes"}, "reflection_context must be a boolean"),
        ({"min_prob": "low"}, "min_prob must be a number"),
    ],
)
def test_invalid_method_settings_are_rejected(tmp_path: Path, settings: dict, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        build_runtime(_config(tmp_path, **settings), run_id="bad")


def test_missing_curriculum_settings_are_rejected(tmp_path: Path) -> None:
    path = _config(tmp_path)
    value = yaml.safe_load(path.read_text())
    del value["method"]["settings"]["ema_eta"]
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="missing=\\['ema_eta'\\]"):
        build_runtime(path, run_id="bad")


def test_activesaddler_requires_epoch_shuffled_task_selection(tmp_path: Path) -> None:
    path = _config(tmp_path)
    value = yaml.safe_load(path.read_text())
    value["optimization"]["task_selection"] = {"type": "fixed", "batch_size": 2}
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="epoch_shuffled"):
        build_runtime(path, run_id="bad")


# --- boundaries -----------------------------------------------------------------------------------------------------


def test_plugins_and_the_core_do_not_depend_on_activesaddler() -> None:
    """Nothing outside the methods imports method code, and the core does not name the method.

    A plugin names the method only to offer its variant for it (``ScenarioComponents.method_variant``), which uses
    the method-neutral support protocol in ``prompting.curriculum``.
    """
    method_free = ("core", "orchestrator", "components", "foundation", "plugins", "prompting", "storage", "providers")
    importers = [
        str(path.relative_to(V3_ROOT))
        for directory in method_free
        for path in (V3_ROOT / directory).rglob("*.py")
        if "autosaddler.v3.methods" in path.read_text()
    ]
    assert importers == []
    core = ("core", "orchestrator", "components", "foundation", "storage", "providers")
    naming = [
        str(path.relative_to(V3_ROOT))
        for directory in core
        for path in (V3_ROOT / directory).rglob("*.py")
        if "activesaddler" in path.read_text().lower()
    ]
    assert naming == []


def test_activesaddler_accepts_only_the_strict_improvement_gate_and_best_on_development() -> None:
    from autosaddler.v3.config.registry import default_registry

    registration = default_registry().methods["activesaddler"]
    assert registration.gates == {"strict_improvement"}
    assert registration.final_selections == {"best_on_development"}
