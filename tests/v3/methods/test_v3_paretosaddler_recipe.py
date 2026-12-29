"""ParetoSaddler as a V3 recipe: its objectives, screen, archive, preparation, prompts and configuration."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "regression"))

from pareto_scenarios import PRICING, PricedEvaluator, _pareto  # noqa: E402
from scenarios import Modules  # noqa: E402

from autosaddler.v3.config.registry import ScenarioRegistration, build_runtime, default_registry  # noqa: E402
from autosaddler.v3.core.domain import ArtifactRef, Cost, Evaluation, Observation, sha256_digest  # noqa: E402
from autosaddler.v3.core.events import EVENT_SCHEMA_VERSION, RunEvent  # noqa: E402
from autosaddler.v3.core.policies import (  # noqa: E402
    BudgetPolicy,
    FixedTaskSelectionPolicy,
    FullOnAcceptDevelopment,
    PolicyBundle,
)
from autosaddler.v3.methods.paretosaddler import paretosaddler_recipe  # noqa: E402
from autosaddler.v3.methods.paretosaddler.policies import (  # noqa: E402
    ParetoFinalSelection,
    ParetoScreenGate,
    ScoreAndCostObjective,
)
from autosaddler.v3.methods.paretosaddler.components import ARCHIVE_NAMESPACE, PREPARATION_NAMESPACE  # noqa: E402
from autosaddler.v3.methods.paretosaddler.cost import PRICE_KEYS, Pricing, cost_record, observation_costs  # noqa: E402
from autosaddler.v3.methods.paretosaddler.screen import (  # noqa: E402
    ParetoScreenParameters,
    dominates,
    mean_cost,
    objective_runs,
    screen,
)
from autosaddler.v3.orchestrator import Orchestrator  # noqa: E402
from autosaddler.v3.plugins.api import SCENARIO_PLUGIN_API_VERSION, ScenarioPlugin  # noqa: E402
from autosaddler.v3.storage.local import LocalRunStore  # noqa: E402

pytest.importorskip("numpy")

CANDIDATE = sha256_digest("candidate")
TIMEOUTS = {"evolve": 30.0, "diagnose_patch": 30.0, "reflect": 30.0}


def _pareto_policies(bundle: PolicyBundle, *, screen=None, mode: str = "score") -> PolicyBundle:
    objective = ScoreAndCostObjective(Pricing(**PRICING))
    return replace(
        bundle,
        objective=objective,
        gate=ParetoScreenGate(dict(screen or {}), objective),
        final_selection=ParetoFinalSelection(mode, objective),
    )


# --- objectives and screen --------------------------------------------------------------------------------------


def _evaluation(purpose: str, scores_by_case: dict[str, list[float]], *, iteration: int = 0) -> Evaluation:
    observations = tuple(
        Observation.create(
            candidate_id=CANDIDATE,
            case_id=case_id,
            split="train",
            repetition=repetition,
            disposition="success",
            score=score,
            evaluator_fingerprint="fixture",
            attempts=1,
            cost=Cost(rollouts=1),
        )
        for case_id, scores in scores_by_case.items()
        for repetition, score in enumerate(scores)
    )
    return Evaluation(
        evaluation_id=f"{purpose}-evaluation",
        candidate_id=CANDIDATE,
        split="train",
        purpose=purpose,
        iteration=iteration,
        requested_case_ids=tuple(scores_by_case),
        observations=observations,
        artifact_dir=ArtifactRef(uri=f"evaluations/{purpose}", kind="evaluation-directory"),
    )


def test_dominates_needs_one_strictly_better_objective() -> None:
    assert dominates((1.0, 1.0), (1.0, 2.0))
    assert dominates((1.0, 1.0), (0.5, 1.0))
    assert not dominates((1.0, 1.0), (1.0, 1.0))
    assert not dominates((1.0, 2.0), (0.5, 1.0))


def test_objective_runs_need_a_positive_cost_for_every_observation() -> None:
    evaluation = _evaluation("train_before", {"a": [1.0, 0.0]})
    with pytest.raises(ValueError, match="no positive task-agent cost"):
        objective_runs(evaluation, 2, {("a", 0): 1.0})
    runs = objective_runs(evaluation, 2, {("a", 0): 1.0, ("a", 1): 3.0})
    assert runs == (((1.0, 1.0), (0.0, 3.0)),)
    assert mean_cost(runs) == 2.0


def test_screen_promotes_a_cheaper_equally_accurate_child_and_declines_an_unsafe_one() -> None:
    before = _evaluation("train_before", {"a": [1.0, 1.0], "b": [1.0, 1.0]})
    after = _evaluation("train_after", {"a": [1.0, 1.0], "b": [1.0, 1.0]})
    parameters = ParetoScreenParameters(repetitions=2, draws=500)
    expensive = objective_runs(before, 2, {(c, r): 4.0 for c in "ab" for r in range(2)})
    cheap = objective_runs(after, 2, {(c, r): 2.0 for c in "ab" for r in range(2)})
    verdict = screen(before, after, expensive, cheap, parameters)
    assert verdict.accepted and verdict.joint_support == 1.0
    assert (verdict.before_cost, verdict.after_cost, verdict.samples_per_arm) == (4.0, 2.0, 4)

    worse = _evaluation("train_after", {"a": [0.0, 0.0], "b": [0.0, 0.0]})
    verdict = screen(
        before, worse, expensive, objective_runs(worse, 2, {(c, r): 1.0 for c in "ab" for r in range(2)}), parameters
    )
    assert not verdict.accepted
    assert verdict.reason.startswith("joint support 0.0000 is below threshold 0.7000")


def test_core_modules_do_not_import_numpy() -> None:
    code = (
        "import sys\n"
        "import autosaddler.v3.cli, autosaddler.v3.config.registry, autosaddler.v3.methods.paretosaddler\n"
        "print('numpy' in sys.modules)\n"
    )
    output = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout
    assert output.strip() == "False"


# --- cost -------------------------------------------------------------------------------------------------------


def test_pricing_prices_cached_input_separately() -> None:
    pricing = Pricing(input_usd_per_million=5.0, cached_input_usd_per_million=0.5, output_usd_per_million=30.0)
    usage = {"input_tokens": 1_000_000, "cached_input_tokens": 400_000, "output_tokens": 100_000}
    assert math.isclose(pricing.price(usage), 0.6 * 5.0 + 0.4 * 0.5 + 0.1 * 30.0)
    with pytest.raises(ValueError, match="requires exactly"):
        Pricing.from_mapping({"input_usd_per_million": 1.0})
    with pytest.raises(ValueError, match="finite nonnegative"):
        Pricing(input_usd_per_million=-1.0, cached_input_usd_per_million=0.0, output_usd_per_million=0.0)


def test_pricing_needs_a_positive_rate() -> None:
    """With every rate zero no observation has a positive cost; the configuration is rejected before any paid work."""
    with pytest.raises(ValueError, match="at least one positive rate"):
        Pricing(input_usd_per_million=0.0, cached_input_usd_per_million=0.0, output_usd_per_million=0.0)
    with pytest.raises(ValueError, match="at least one positive rate"):
        Pricing.from_mapping({key: 0 for key in PRICE_KEYS})
    assert Pricing(input_usd_per_million=0.0, cached_input_usd_per_million=0.0, output_usd_per_million=1.0)


def test_an_observation_cost_counts_uncached_input_as_its_price_does() -> None:
    pricing = Pricing(input_usd_per_million=1.0, cached_input_usd_per_million=0.0, output_usd_per_million=0.0)
    recorded = {"role": "task_agent", "input_tokens": 10, "cached_input_tokens": 3, "uncached_input_tokens": 5}
    derived = {"role": "task_agent", "input_tokens": 10, "cached_input_tokens": 3}
    record = cost_record([recorded, derived], pricing)
    assert record["uncached_input_tokens"] == 5 + 7
    assert math.isclose(record["currency_amount"], (5 + 7) / 1_000_000)
    with pytest.raises(ValueError, match="cannot exceed input_tokens"):
        pricing.price({"input_tokens": 2, "cached_input_tokens": 3})
    # Also when the uncached count is recorded.
    malformed = {"role": "task_agent", "input_tokens": 2, "cached_input_tokens": 3, "uncached_input_tokens": 0}
    with pytest.raises(ValueError, match="cannot exceed input_tokens"):
        pricing.price(malformed)
    with pytest.raises(ValueError, match="cannot exceed input_tokens"):
        cost_record([malformed], pricing)


def _event(sequence: int, event_type: str, operation_id: str, payload: dict) -> RunEvent:
    return RunEvent(
        schema_version=EVENT_SCHEMA_VERSION,
        sequence=sequence,
        timestamp="2026-01-01T00:00:00Z",
        run_id="run",
        event_type=event_type,
        operation_id=operation_id,
        payload=payload,
    )


def test_observation_cost_is_the_task_agent_usage_of_the_completing_attempt() -> None:
    pricing = Pricing(**PRICING)
    attempt = {"evaluation_operation_id": "eval", "case_id": "a", "repetition": 0}

    def usage(sequence, attempt_id, tokens, role="task_agent"):
        return _event(
            sequence,
            "ModelUsageObserved",
            f"{attempt_id}:model-usage:{sequence}",
            {"attempt_operation_id": attempt_id, "usage": {"input_tokens": tokens, "role": role}},
        )

    events = [
        usage(1, "attempt-1", 100),  # a failed first attempt: not the observation's cost
        _event(2, "EvaluationAttemptCompleted", "attempt-1", attempt),
        usage(3, "attempt-2", 3),
        usage(4, "attempt-2", 4),
        usage(5, "attempt-2", 50, role="judge"),
        _event(6, "EvaluationAttemptCompleted", "attempt-2", attempt),
        _event(7, "EvaluationAttemptCompleted", "other", {**attempt, "evaluation_operation_id": "other-eval"}),
    ]
    assert observation_costs(events, "eval", pricing) == {("a", 0): 7.0}


def test_observation_without_complete_task_agent_usage_has_no_price() -> None:
    pricing = Pricing(**PRICING)

    def attempt(sequence, case_id):
        payload = {"evaluation_operation_id": "eval", "case_id": case_id, "repetition": 0}
        return _event(sequence, "EvaluationAttemptCompleted", f"attempt-{case_id}", payload)

    def usage(sequence, case_id, **fields):
        return _event(
            sequence,
            "ModelUsageObserved",
            f"attempt-{case_id}:model-usage:{sequence}",
            {
                "attempt_operation_id": f"attempt-{case_id}",
                "usage": {"input_tokens": 5, "role": "task_agent", **fields},
            },
        )

    events = [
        usage(1, "complete", usage_incomplete=False),
        attempt(2, "complete"),
        usage(3, "partial", usage_incomplete=False),
        usage(4, "partial", usage_incomplete=True),  # for example a call without a cached-input count
        attempt(5, "partial"),
        usage(6, "judged-only", role="judge"),
        attempt(7, "judged-only"),
        attempt(8, "no-usage"),
    ]
    assert observation_costs(events, "eval", pricing) == {("complete", 0): 5.0}
    evaluation = _evaluation("train_before", {"partial": [1.0]})
    with pytest.raises(ValueError, match="no positive task-agent cost"):
        objective_runs(evaluation, 1, observation_costs(events, "eval", pricing))


# --- the recipe on the fake scenario ----------------------------------------------------------------------------


def _run(tmp_path: Path, *, final_selection: str = "score", prompt_overlay=None, hook=None, **options):
    m = Modules.load("v3")
    run = _pareto(m, tmp_path / "run", "pareto-unit", hook, final_selection=final_selection, **options)
    if prompt_overlay is not None:
        run = prompt_overlay(m, run)
    recipe = paretosaddler_recipe(
        _pareto_policies(run.policies, screen=run.engine_options["pareto_screen"], mode=final_selection),
        prepare_timeout_seconds=30.0,
    )
    orchestrator = Orchestrator(
        store=run.store,
        scenario=run.scenario,
        provider=run.provider,
        recipe=recipe,
        budget=run.policies.budget,
        session_timeouts=TIMEOUTS,
    )
    return orchestrator.run(), run.store


def _payloads(store, event_type, namespace=None):
    return [
        event.payload
        for event in store.events_of_type(event_type)
        if namespace is None or event.payload.get("namespace") == namespace
    ]


def test_promoted_child_dominated_on_development_keeps_the_current(tmp_path: Path) -> None:
    def child(case_id, repetition, split):
        return (1.0, 1) if split == "train" else (0.8, 5)

    result, store = _run(tmp_path, objectives={"baseline": (1.0, 4), "improved": child})
    decision = _payloads(store, "AcceptanceDecided")[0]
    completed = _payloads(store, "IterationCompleted")[0]
    seed_id = _payloads(store, "ExtensionStateChanged", ARCHIVE_NAMESPACE)[0]["current_candidate_id"]
    assert decision["verdict"]["accepted"] is True
    assert completed["accepted"] is True and completed["outcome"] == "accepted"
    assert completed["promoted_candidate_id"] == decision["candidate_id"]
    assert completed["resulting_candidate_id"] == completed["current_candidate_id"] == seed_id
    assert completed["archive_candidate_ids"] == [seed_id]
    assert result.selected_candidate_id == seed_id


@pytest.mark.parametrize(("preference", "expected"), [("score", "seed"), ("cost", "child"), ("pareto", "child")])
def test_final_selection_records_the_archive(tmp_path: Path, preference: str, expected: str) -> None:
    result, store = _run(tmp_path, final_selection=preference, objectives={"baseline": (1.0, 4), "improved": (0.95, 2)})
    seed_id, child_id = _payloads(store, "ExtensionStateChanged", ARCHIVE_NAMESPACE)[-1]["archive_candidate_ids"]
    assert result.selected_candidate_id == {"seed": seed_id, "child": child_id}[expected]
    output = store.read_json("result.json")
    assert output["current_candidate_id"] == child_id
    assert output["archive_candidate_ids"] == [seed_id, child_id]
    assert [(member["development_aggregate"], member["development_cost"]) for member in output["archive"]] == [
        (1.0, 4.0),
        (0.95, 2.0),
    ]
    assert store.events_of_type("RunCompleted")[-1].payload["archive"] == output["archive"]


def test_overlay_runs_a_prepare_session_with_archive_and_cost_files(tmp_path: Path) -> None:
    _, store = _run(
        tmp_path,
        objectives={"baseline": (1.0, 4), "improved": (0.95, 2), "next": (1.0, 1)},
        patches=("improved", "next"),
        train=("train-a", "train-b", "train-c", "train-d"),
        max_iterations=2,
    )
    requests = {
        path.parent.name: json.loads(path.read_text()) for path in (store.run_dir / "sessions").glob("*/request.json")
    }
    kinds = {request["spec"]["kind"] for request in requests.values()}
    assert "prepare" in kinds and "evolve" not in kinds
    prepare = next(request for request in requests.values() if request["spec"]["kind"] == "prepare")
    files = prepare["spec"]["workspace_files"]
    archive = json.loads(files[".autosaddler/pareto/archive.json"])
    assert [member["development_cost"] for member in archive["members"]] == [4.0, 2.0]
    assert "Fixed-Current Preparation" in prepare["spec"]["task_prompt"]
    assert "ParetoSaddler Objectives" in prepare["spec"]["system_context"]
    assert set(prepare["spec"]["output_schema"]["required"]) >= {"changed_paths", "donor_candidate_ids"}
    diagnose = next(request for request in requests.values() if request["spec"]["kind"] == "diagnose_patch")
    costs = json.loads(diagnose["spec"]["workspace_files"][".autosaddler/pareto/training_costs.json"])
    assert {entry["task_agent_cost"] for entry in costs["observations"]} <= {4.0, 2.0}
    preparation = _payloads(store, "ExtensionStateChanged", PREPARATION_NAMESPACE)[0]
    assert preparation["status"] == "unchanged"
    reflections = _payloads(store, "DeferredWorkScheduled")
    assert "preparation" not in reflections[0] and reflections[1]["preparation"] == preparation


def _preparing(updates_text: str, *, fail_apply: bool = False, donors: list[str] | None = None):
    def wrap(m, run):
        delegate = run.scenario.prompt_pack

        class PreparingPromptPack:
            def session(self, kind, context):
                spec = delegate.session(kind, context)
                if "fixed_current_candidate_id" not in context:
                    return spec
                response = json.loads(spec.workspace_files[".autosaddler/fake_response.json"])
                schema = dict(spec.output_schema)
                schema["properties"] = {**schema["properties"], "updates": {}}
                spec = replace(spec, output_schema=schema)
                return replace(
                    spec,
                    workspace_files={
                        **spec.workspace_files,
                        ".autosaddler/fake_response.json": json.dumps(
                            {
                                **response,
                                "updates": {"instruction": updates_text},
                                **({} if donors is None else {"donor_candidate_ids": donors}),
                            }
                        ),
                    },
                )

        scenario = replace(run.scenario, prompt_pack=PreparingPromptPack())
        if fail_apply:
            harness = scenario.harness_space

            class FailingApply:
                def __getattr__(self, name):
                    return getattr(harness, name)

                def apply_mutation(self, session, outcome):
                    if session.context.patch_label == "preparation":
                        raise ValueError("unsafe preparation")
                    return harness.apply_mutation(session, outcome)

            scenario = replace(scenario, harness_space=FailingApply())
        run.scenario = scenario
        return run

    return wrap


def test_preparation_that_edits_the_current_becomes_the_working_harness(tmp_path: Path) -> None:
    _, store = _run(
        tmp_path,
        prompt_overlay=_preparing("prepared"),
        objectives={"baseline": (1.0, 4), "improved": (0.95, 2), "prepared": (0.95, 2), "next": (1.0, 1)},
        patches=("improved", "next"),
        train=("train-a", "train-b", "train-c", "train-d"),
        max_iterations=2,
    )
    preparation = _payloads(store, "ExtensionStateChanged", PREPARATION_NAMESPACE)[0]
    assert preparation["status"] == "prepared"
    finalized = [payload for payload in _payloads(store, "CandidateFinalized") if payload.get("kind") == "preparation"]
    assert finalized[0]["candidate"]["candidate_id"] == preparation["prepared_candidate_id"]
    train_before = [
        payload["evaluation"]
        for payload in _payloads(store, "EvaluationCompleted")
        if payload["evaluation"]["purpose"] == "train_before" and payload["evaluation"]["iteration"] == 1
    ]
    assert train_before[0]["candidate_id"] == preparation["prepared_candidate_id"]


def test_rejected_preparation_ends_the_iteration_with_the_current(tmp_path: Path) -> None:
    _, store = _run(
        tmp_path,
        prompt_overlay=_preparing("prepared", fail_apply=True),
        objectives={"baseline": (1.0, 4), "improved": (0.95, 2), "prepared": (0.95, 2), "next": (1.0, 1)},
        patches=("improved", "next"),
        train=("train-a", "train-b", "train-c", "train-d"),
        max_iterations=2,
    )
    preparation = _payloads(store, "ExtensionStateChanged", PREPARATION_NAMESPACE)[0]
    assert preparation["status"] == "rejected" and preparation["prepared_candidate_id"] is None
    assert "unsafe preparation" in preparation["rationale"]
    completed = _payloads(store, "IterationCompleted")[1]
    assert completed["outcome"] == "mutation_rejected"
    assert completed["resulting_candidate_id"] == preparation["base_candidate_id"]
    assert completed["evaluated_candidate_ids"] == [preparation["base_candidate_id"]]
    assert completed["promoted_candidate_id"] is None


_PREPARING = {
    "objectives": {"baseline": (1.0, 4), "improved": (0.95, 2), "prepared": (0.95, 2), "next": (1.0, 1)},
    "patches": ("improved", "next"),
    "train": ("train-a", "train-b", "train-c", "train-d"),
    "max_iterations": 2,
}


def test_a_session_runner_error_during_preparation_fails_the_run(tmp_path: Path, monkeypatch) -> None:
    """Only the preparation's change can be rejected; an error of the session runner (here a corrupt record) is not
    a rejected preparation."""
    from autosaddler.v3.foundation import sessions

    ensure = sessions.SessionRunner.ensure

    async def corrupt(self, *, logical_operation_id, spec, **options):
        if spec.kind == "prepare":
            raise ValueError("Invalid JSON in a recorded session request")
        return await ensure(self, logical_operation_id=logical_operation_id, spec=spec, **options)

    monkeypatch.setattr(sessions.SessionRunner, "ensure", corrupt)
    with pytest.raises(ValueError, match="Invalid JSON in a recorded session request"):
        _run(tmp_path, prompt_overlay=_preparing("prepared"), **_PREPARING)
    store = LocalRunStore(run_dir=tmp_path / "run", run_id="pareto-unit")
    assert _payloads(store, "ExtensionStateChanged", PREPARATION_NAMESPACE) == []


def test_a_run_stopped_after_the_prepared_candidate_resumes_to_the_same_log(tmp_path: Path) -> None:
    """A crash between the prepared candidate (CandidateFinalized) and the preparation's record resumes from the
    recorded candidate, with its donors and rationale, without running the preparation again."""
    _, uninterrupted = _run(tmp_path / "uninterrupted", prompt_overlay=_preparing("prepared"), **_PREPARING)

    def crash(event):
        if event.event_type == "CandidateFinalized" and event.payload.get("kind") == "preparation":
            raise RuntimeError("crash after the prepared candidate")

    with pytest.raises(RuntimeError, match="crash after the prepared candidate"):
        _run(tmp_path / "resumed", prompt_overlay=_preparing("prepared"), hook=crash, **_PREPARING)
    stopped = LocalRunStore(run_dir=tmp_path / "resumed/run", run_id="pareto-unit")
    assert _payloads(stopped, "ExtensionStateChanged", PREPARATION_NAMESPACE) == []

    class Unprepared:
        """The resumed preparation session must not run again: its recorded candidate decides."""

        def __call__(self, m, run):
            run = _preparing("prepared")(m, run)
            harness = run.scenario.harness_space

            class NoPreparation:
                def __getattr__(self, name):
                    return getattr(harness, name)

                def begin_mutation(self, parent, context):
                    assert context.patch_label != "preparation", "the preparation ran again"
                    return harness.begin_mutation(parent, context)

            run.scenario = replace(run.scenario, harness_space=NoPreparation())
            return run

    _, resumed = _run(tmp_path / "resumed", prompt_overlay=Unprepared(), **_PREPARING)

    def log(store):
        return [
            (event.event_type, event.operation_id.split(":run:")[0], _without_invocation(event.payload))
            for event in store.events()
            if event.event_type not in {"RunStarted", "RunResumed", "RunInterrupted", "RunCompleted"}
        ]

    assert log(resumed) == log(uninterrupted)
    (preparation,) = _payloads(resumed, "ExtensionStateChanged", PREPARATION_NAMESPACE)
    (prepared,) = [
        payload for payload in _payloads(resumed, "CandidateFinalized") if payload.get("kind") == "preparation"
    ]
    assert preparation["status"] == "prepared"
    assert preparation["prepared_candidate_id"] == prepared["candidate"]["candidate_id"]
    assert preparation["rationale"] == prepared["preparation_rationale"]


def _without_invocation(payload) -> str:
    volatile = {"wall_seconds", "run_invocation_id"}
    return json.dumps({key: value for key, value in payload.items() if key not in volatile}, sort_keys=True)


def test_a_batch_run_without_every_task_agent_cost_fails_before_the_diagnosis(tmp_path: Path) -> None:
    """The screen needs a positive cost for every observation of the batch run; without one the run fails right
    after that run, before it pays for the diagnosis session and the child's batch run."""

    def baseline(case_id, repetition, split):
        return (1.0, 0 if (split, case_id, repetition) == ("train", "train-a", 1) else 4)

    with pytest.raises(ValueError, match="train-a/1 has no positive task-agent cost"):
        _run(tmp_path, objectives={"baseline": baseline, "improved": (1.0, 2)})
    store = LocalRunStore(run_dir=tmp_path / "run", run_id="pareto-unit")
    purposes = [payload["evaluation"]["purpose"] for payload in _payloads(store, "EvaluationCompleted")]
    assert purposes == ["development", "train_before"]
    assert _payloads(store, "SessionStarted") == []


def test_preparation_naming_an_ineligible_donor_fails(tmp_path: Path) -> None:
    """Donors must be eligible archive members (the research branch's output schema enumerated them). This fake's
    edits are applied from the output, so the attempts leave their workspaces unchanged and are retried."""
    _, store = _run(
        tmp_path,
        prompt_overlay=_preparing("prepared", donors=["sha256:" + "0" * 64]),
        objectives={"baseline": (1.0, 4), "improved": (0.95, 2), "prepared": (0.95, 2), "next": (1.0, 1)},
        patches=("improved", "next"),
        train=("train-a", "train-b", "train-c", "train-d"),
        max_iterations=2,
    )
    preparation = _payloads(store, "ExtensionStateChanged", PREPARATION_NAMESPACE)[0]
    assert preparation["status"] == "failed_unchanged"
    assert preparation["prepared_candidate_id"] == preparation["base_candidate_id"]
    assert "donor_candidate_ids" in preparation["rationale"] and "is not one of" in preparation["rationale"]


def test_recipe_describes_its_steps_and_settings() -> None:
    bundle = PolicyBundle(
        task_selection=FixedTaskSelectionPolicy(batch_size=1),
        gate=None,
        development=FullOnAcceptDevelopment(),
        final_selection=None,
        budget=BudgetPolicy(max_rollouts=10, max_iterations=1),
    )
    recipe = paretosaddler_recipe(_pareto_policies(bundle, screen={"draws": 100}), prepare_timeout_seconds=30.0)
    recipe.validate()
    description = recipe.describe()
    assert [step["component"] for step in description["iteration"]] == [
        "archive_current",
        "fixed_batch",
        "archive_preparation",
        "minibatch_run_without_early_exit",
        "failure_driven_patch",
        "quality_cost_screen",
        "development_on_promotion",
    ]
    assert description["final"] == "archive_score"
    assert description["prompt_overlay"] == "paretosaddler"
    assert description["parameters"]["screen"] == {
        "draws": 100,
        "rng_seed": 42,
        "max_accuracy_drop": 0.1,
        "joint_support_threshold": 0.7,
    }
    assert description["session_kinds"] == ["prepare"]
    assert recipe.session_timeouts == {"prepare": 30.0}
    with pytest.raises(ValueError, match="objective.type score_and_cost"):
        paretosaddler_recipe(bundle, prepare_timeout_seconds=30.0)
    other = ScoreAndCostObjective(Pricing(**{**PRICING, "output_usd_per_million": 1.0}))
    with pytest.raises(ValueError, match="gate.type pareto_screen"):
        paretosaddler_recipe(
            replace(_pareto_policies(bundle), gate=ParetoScreenGate({}, other)), prepare_timeout_seconds=30.0
        )


# --- configuration ----------------------------------------------------------------------------------------------


def _priced_fake(*, settings, base_dir, run_dir, store, ledger):
    from autosaddler.v3.config.registry import _fake_scenario

    scenario = _fake_scenario(settings=settings, base_dir=base_dir, run_dir=run_dir, store=store, ledger=ledger)
    evaluator = PricedEvaluator(
        Modules.load("v3"),
        harness_space=scenario.harness_space,
        ledger=ledger,
        objectives={"baseline": (1.0, 4), "improved": (1.0, 2)},
    )
    return replace(scenario, name="priced_fake", evaluator=evaluator, task_agent_usage=True, evaluation_repetitions=2)


def _config(
    tmp_path: Path, *, scenario: str = "priced_fake", settings: dict | None = None, optimization: dict | None = None
) -> Path:
    value = {
        "schema_version": "autosaddler/v3",
        "method": {"type": "paretosaddler", "settings": settings or {}},
        "scenario": {
            "type": scenario,
            "settings": {
                "baseline": {"instruction": "baseline"},
                "target_component": "instruction",
                "improved_text": "improved",
                "train_case_ids": ["train-a", "train-b"],
                "development_case_ids": ["dev-a"],
            },
        },
        "optimization": {
            "task_selection": {"type": "fixed", "batch_size": 2},
            "objective": {"type": "score_and_cost", "settings": {"pricing": PRICING}},
            "gate": {"type": "pareto_screen"},
            "development": {"type": "full_on_accept"},
            "final_selection": {"type": "pareto"},
            "budget": {"max_rollouts": 100, "max_iterations": 1},
            "diagnosis_patch_timeout_seconds": 10,
            "selection_timeout_seconds": 20,
            **(optimization or {}),
        },
        "provider": {
            "type": "fake",
            "capabilities": ["read_workspace", "edit_workspace", "load_skills"],
            "settings": {},
        },
        "storage": {"type": "local", "run_root": str(tmp_path / "runs")},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


def _registry():
    registry = default_registry()
    registry.register_scenario(
        ScenarioRegistration(
            plugin=ScenarioPlugin(name="priced_fake", api_version=SCENARIO_PLUGIN_API_VERSION, factory=_priced_fake),
            source="builtin",
        )
    )
    return registry


def test_registry_runs_paretosaddler_and_records_its_recipe(tmp_path: Path) -> None:
    runtime = build_runtime(_config(tmp_path), run_id="pareto-config", registry=_registry())
    result = runtime.orchestrator.run()
    run_dir = runtime.store.run_dir
    recipe = json.loads((run_dir / "resolved/recipe.json").read_text())
    assert recipe["method"] == "paretosaddler" and recipe["prompt_overlay"] == "paretosaddler"
    kinds = json.loads((run_dir / "resolved/schemas/session_outputs.json").read_text())["kinds"]
    assert kinds == ["prepare", "diagnose_patch", "reflect"]
    assert runtime.recipe.session_timeouts == {"prepare": 20}
    policies = json.loads((run_dir / "resolved/policies.json").read_text())
    assert policies["objective"] == {"type": "score_and_cost", "settings": {"pricing": PRICING}}
    assert policies["gate"] == {"type": "pareto_screen"} and policies["final_selection"] == {"type": "pareto"}
    assert result.selected_candidate_id == runtime.store.read_json("result.json")["current_candidate_id"]


def test_resuming_a_completed_run_keeps_its_pareto_projections(tmp_path: Path) -> None:
    config = _config(tmp_path)
    build_runtime(config, run_id="pareto-completed", registry=_registry()).orchestrator.run()
    run_dir = tmp_path / "runs/pareto-completed"
    snapshot = json.loads((run_dir / "snapshot.json").read_text())
    dag = json.loads((run_dir / "evolution_dag.json").read_text())
    assert "pareto" in snapshot and "archive_candidate_ids" in dag

    resumed = build_runtime(config, run_id="pareto-completed", registry=_registry())
    resumed.orchestrator.run()

    assert json.loads((run_dir / "snapshot.json").read_text()) == snapshot
    assert json.loads((run_dir / "evolution_dag.json").read_text()) == dag


def test_a_runtime_writes_its_projections_with_the_pareto_extension_only(tmp_path: Path, monkeypatch) -> None:
    from autosaddler.v3.storage.local import LocalRunStore

    refresh = LocalRunStore.refresh_projections
    extensions: list[bool] = []

    def recording(store: LocalRunStore) -> None:
        extensions.append(store.projection_extension is not None)
        refresh(store)

    monkeypatch.setattr(LocalRunStore, "refresh_projections", recording)
    build_runtime(_config(tmp_path), run_id="pareto-projections", registry=_registry())
    # Written once, when the store is initialized, and already with the recipe's extension.
    assert extensions == [True]


def test_registry_rejects_scenarios_without_task_agent_usage(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"needs scenario features \['task_agent_usage'\]"):
        build_runtime(_config(tmp_path, scenario="fake"), run_id="no-usage", registry=_registry())
    assert not list((tmp_path / "runs").glob("*/sessions/*"))


@pytest.mark.parametrize(
    ("settings", "optimization", "message"),
    [
        ({"pricing": PRICING}, {}, r"method.settings for paretosaddler: extra=\['pricing'\]"),
        ({}, {"objective": {"type": "score_and_cost"}}, "pricing is required"),
        ({}, {"objective": {"type": "score_and_cost", "settings": {"pricing": {}}}}, "requires exactly"),
        ({}, {"objective": {"type": "score"}}, "gate 'pareto_screen' does not support objective 'score'"),
        ({}, {"final_selection": {"type": "pareto", "settings": {"mode": "accuracy"}}}, "mode must be one of"),
        ({}, {"gate": {"type": "pareto_screen", "settings": {"draws": 0}}}, "draws must be an integer"),
        ({}, {"gate": {"type": "pareto_screen", "settings": {"seed": 1}}}, r"pareto_screen: \['seed'\]"),
        (
            {},
            {"gate": {"type": "strict_improvement"}, "objective": {"type": "score"}},
            "final_selection 'pareto' does not support objective 'score'",
        ),
        (
            {},
            {
                "objective": {"type": "score"},
                "gate": {"type": "strict_improvement"},
                "final_selection": {"type": "best_on_development"},
            },
            "method 'paretosaddler' does not accept gate 'strict_improvement'",
        ),
    ],
)
def test_registry_validates_paretosaddler_settings(
    tmp_path: Path, settings: dict, optimization: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_runtime(
            _config(tmp_path, settings=settings, optimization=optimization), run_id="bad-settings", registry=_registry()
        )
    assert not list((tmp_path / "runs").glob("*/sessions/*"))


def test_autosaddler_does_not_accept_the_pareto_policies(tmp_path: Path) -> None:
    path = _config(tmp_path)
    value = yaml.safe_load(path.read_text())
    value["method"] = {"type": "autosaddler"}
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    with pytest.raises(ValueError, match="method 'autosaddler' does not accept gate 'pareto_screen'"):
        build_runtime(path, run_id="autosaddler-pareto", registry=_registry())
