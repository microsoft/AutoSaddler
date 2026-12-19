"""The orchestrator runs any recipe through the same lifecycle. These tests use toy components only."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from autosaddler.v3.core.domain import canonical_json, sha256_digest
from autosaddler.v3.core.policies import BudgetPolicy
from autosaddler.v3.orchestrator import FinalChoice, Iteration, Orchestrator, Outcome, Recipe, RecipeError, Services
from autosaddler.v3.plugins.fake import FakeScenarioSettings, build_fake_components
from autosaddler.v3.providers.fake import FakeAgentProvider, PaidWorkLedger
from autosaddler.v3.storage.local import LocalRunStore

TIMEOUTS = {"evolve": 5.0, "diagnose_patch": 5.0, "reflect": 5.0}


# --- toy components ---------------------------------------------------------------------------------------------


@dataclass
class Log:
    entries: list[str] = field(default_factory=list)


@dataclass
class Step:
    name: str
    role: str
    log: Log
    requires: frozenset[str] = frozenset()
    provides: frozenset[str] = frozenset()
    action: object = None

    async def run(self, iteration: Iteration, services: Services) -> None:
        self.log.entries.append(f"step:{self.name}:{iteration.number}")
        for slot in self.provides - {"outcome"}:
            iteration.put(slot, slot)
        if callable(self.action):
            self.action(iteration, services)


@dataclass
class SeedOutcome:
    """Finishes the iteration with the seed as the result; optionally exits early."""

    label: str = "declined"
    early: bool = False

    def __call__(self, iteration: Iteration, services: Services) -> None:
        seed = services.state().candidates[services.state().accepted_candidate_ids[0]]
        iteration.record_evaluated(seed)
        outcome = Outcome(label=self.label, accepted=False, resulting_candidate=seed)
        if self.early:
            iteration.exit_early(outcome)
        else:
            iteration.finish(outcome)


@dataclass
class StateRecorder:
    name: str
    log: Log
    requires: frozenset[str] = frozenset()
    schedule_deferred: bool = False
    deferred_spends_rollout: bool = False
    deferred_handlers: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schedule_deferred:
            self.deferred_handlers = {"toy": self._handle}

    async def update(self, iteration: Iteration, services: Services) -> None:
        self.log.entries.append(f"state:{self.name}:{iteration.number}:{iteration.outcome.label}")
        if self.schedule_deferred:
            obligation_id = sha256_digest(canonical_json({"iteration": iteration.number, "kind": "toy"}))
            services.store.append(
                "DeferredWorkScheduled",
                services.op("iteration", iteration.number, "deferred-toy"),
                {"obligation_id": obligation_id, "owning_iteration": iteration.number, "session_kind": "toy"},
            )

    async def _handle(self, obligation_id, obligation, services: Services) -> None:
        self.log.entries.append(f"deferred:{obligation['owning_iteration']}")
        if self.deferred_spends_rollout:
            seed = services.state().candidates[services.state().accepted_candidate_ids[0]]
            await services.evaluations.ensure(
                logical_operation_id=services.op("deferred", obligation_id, "evaluate"),
                candidate=seed,
                cases=services.scenario.train_cases,
                purpose="train_before",
                iteration=int(obligation["owning_iteration"]),
            )
        services.store.append(
            "DeferredWorkCompleted",
            services.op("deferred", obligation_id, "complete"),
            {"obligation_id": obligation_id},
        )


@dataclass
class SeedDevelopment:
    name: str = "seed_development"

    async def run(self, services: Services) -> None:
        seed = services.state().candidates[services.state().accepted_candidate_ids[0]]
        await services.evaluations.ensure(
            logical_operation_id=services.op("seed", "development"),
            candidate=seed,
            cases=services.scenario.development_cases,
            purpose="development",
            iteration=0,
        )


@dataclass
class BestSeed:
    name: str = "best_seed"

    def select(self, services: Services) -> FinalChoice:
        state = services.state()
        seed_id = state.accepted_candidate_ids[0]
        evaluation = next(e for e in state.evaluations.values() if e.candidate_id == seed_id)
        return FinalChoice(candidate=state.candidates[seed_id], evaluation=evaluation, score=evaluation.aggregate_score)


def _fixture(tmp_path: Path, run_id: str = "toy-run", hook=None):
    run_dir = tmp_path / "run"
    store = LocalRunStore(run_dir=run_dir, run_id=run_id, transition_hook=hook)
    store.initialize(resolved_config={"schema_version": "autosaddler/v3"}, resolved_entities={})
    ledger = PaidWorkLedger(run_dir / "audit/fake_paid_work.jsonl")
    scenario = build_fake_components(
        settings=FakeScenarioSettings(
            baseline={"instruction": "baseline"},
            target_component="instruction",
            improved_text="improved",
            train_case_ids=("train-a",),
            development_case_ids=("dev-a",),
        ),
        run_dir=run_dir,
        store=store,
        ledger=ledger,
    )
    return store, scenario, FakeAgentProvider(ledger), ledger


def _orchestrator(tmp_path, recipe, *, max_iterations=2, max_rollouts=100, hook=None):
    store, scenario, provider, ledger = _fixture(tmp_path, hook=hook)
    orchestrator = Orchestrator(
        store=store,
        scenario=scenario,
        provider=provider,
        recipe=recipe,
        budget=BudgetPolicy(max_rollouts=max_rollouts, max_iterations=max_iterations),
        session_timeouts=TIMEOUTS,
    )
    return orchestrator, store, ledger


def _recipe(log: Log, *, early: bool = False, deferred: bool = False, deferred_spends_rollout: bool = False) -> Recipe:
    return Recipe(
        method="toy",
        start=(SeedDevelopment(),),
        iteration=(
            Step("pick", "working_harness", log, provides=frozenset({"working"})),
            Step(
                "decide",
                "gate",
                log,
                requires=frozenset({"working"}),
                provides=frozenset({"outcome"}),
                action=SeedOutcome(label="no_change" if early else "declined", early=early),
            ),
            Step("after", "development", log, requires=frozenset({"working"})),
        ),
        state=(
            StateRecorder(
                "recorder", log, schedule_deferred=deferred, deferred_spends_rollout=deferred_spends_rollout
            ),
        ),
        final=BestSeed(),
    )


# --- recipe checks ----------------------------------------------------------------------------------------------


def test_recipe_rejects_input_not_produced_by_an_earlier_step() -> None:
    log = Log()
    recipe = Recipe(
        method="bad",
        iteration=(
            Step("gate", "gate", log, requires=frozenset({"child"}), provides=frozenset({"outcome"})),
            Step("patch", "harness_update", log, provides=frozenset({"child"})),
        ),
        final=BestSeed(),
    )
    with pytest.raises(RecipeError, match=r"step 1 \(gate: gate\) needs \['child'\]"):
        recipe.validate()


@pytest.mark.parametrize(
    ("recipe_factory", "message"),
    [
        (lambda log: Recipe(method="", iteration=(), final=BestSeed()), "needs a method name"),
        (lambda log: Recipe(method="m", iteration=(), final=BestSeed()), "no iteration steps"),
        (
            lambda log: Recipe(method="m", iteration=(Step("x", "dance", log, provides=frozenset({"outcome"})),), final=BestSeed()),
            "unknown role 'dance'",
        ),
        (
            lambda log: Recipe(method="m", iteration=(Step("x", "gate", log),), final=BestSeed()),
            "no step that decides the iteration outcome",
        ),
        (
            lambda log: Recipe(
                method="m",
                iteration=(Step("x", "gate", log, provides=frozenset({"outcome"})), Step("x", "development", log)),
                final=BestSeed(),
            ),
            "repeats step names",
        ),
        (
            lambda log: Recipe(
                method="m",
                iteration=(Step("x", "gate", log, provides=frozenset({"outcome"})),),
                state=(StateRecorder("s", log, requires=frozenset({"curriculum"})),),
                final=BestSeed(),
            ),
            "state component 's' needs \\['curriculum'\\]",
        ),
        (
            lambda log: Recipe(
                method="m",
                iteration=(Step("x", "gate", log, provides=frozenset({"outcome"})),),
                state=(StateRecorder("a", log, schedule_deferred=True), StateRecorder("b", log, schedule_deferred=True)),
                final=BestSeed(),
            ),
            "handled by both",
        ),
    ],
)
def test_recipe_validation_errors(recipe_factory, message: str) -> None:
    with pytest.raises(RecipeError, match=message):
        recipe_factory(Log()).validate()


def test_orchestrator_checks_the_recipe_before_any_work(tmp_path: Path) -> None:
    log = Log()
    recipe = Recipe(method="m", iteration=(Step("x", "gate", log),), final=BestSeed())
    with pytest.raises(RecipeError):
        _orchestrator(tmp_path, recipe)
    assert not (tmp_path / "run/audit/fake_paid_work.jsonl").exists()


def test_recipe_describe_lists_roles_in_order() -> None:
    description = _recipe(Log()).describe()
    assert description["method"] == "toy"
    assert [item["role"] for item in description["iteration"]] == ["working_harness", "gate", "development"]


# --- lifecycle --------------------------------------------------------------------------------------------------


def test_lifecycle_runs_steps_then_state_then_records(tmp_path: Path) -> None:
    log = Log()
    orchestrator, store, _ = _orchestrator(tmp_path, _recipe(log))

    result = orchestrator.run()

    assert log.entries == [
        "step:pick:0",
        "step:decide:0",
        "step:after:0",
        "state:recorder:0:declined",
        "step:pick:1",
        "step:decide:1",
        "step:after:1",
        "state:recorder:1:declined",
    ]
    completed = store.events_of_type("IterationCompleted")
    assert [event.payload["outcome"] for event in completed] == ["declined", "declined"]
    assert result.iterations == 2
    assert store.events()[-1].event_type == "RunCompleted"


def test_early_exit_skips_remaining_steps_but_still_updates_state(tmp_path: Path) -> None:
    log = Log()
    orchestrator, store, _ = _orchestrator(tmp_path, _recipe(log, early=True), max_iterations=1)

    orchestrator.run()

    assert log.entries == ["step:pick:0", "step:decide:0", "state:recorder:0:no_change"]
    assert store.events_of_type("IterationCompleted")[0].payload["outcome"] == "no_change"


def test_deferred_work_runs_before_the_next_iteration_and_at_the_end(tmp_path: Path) -> None:
    log = Log()
    orchestrator, _, _ = _orchestrator(tmp_path, _recipe(log, deferred=True))

    orchestrator.run()

    assert log.entries.index("deferred:0") < log.entries.index("step:pick:1")
    assert log.entries[-1] == "deferred:1"


def test_unknown_deferred_kind_fails_the_run(tmp_path: Path) -> None:
    log = Log()
    recipe = _recipe(log, deferred=True)
    recipe = Recipe(method=recipe.method, start=recipe.start, iteration=recipe.iteration, final=recipe.final,
                    state=(StateRecorder("recorder", log, schedule_deferred=True),))
    orchestrator, store, _ = _orchestrator(tmp_path, recipe)
    orchestrator._deferred_handlers = {}

    with pytest.raises(ValueError, match="Unknown deferred session kind: toy"):
        orchestrator.run()
    assert store.events()[-1].event_type == "RunFailed"


def test_step_that_produces_undeclared_values_fails(tmp_path: Path) -> None:
    log = Log()

    def sneaky(iteration: Iteration, services: Services) -> None:
        iteration.put("undeclared", 1)

    recipe = _recipe(log)
    steps = (Step("pick", "working_harness", log, provides=frozenset({"working"}), action=sneaky), *recipe.iteration[1:])
    recipe = Recipe(method="toy", start=recipe.start, iteration=steps, state=recipe.state, final=recipe.final)
    orchestrator, _, _ = _orchestrator(tmp_path, recipe)

    with pytest.raises(RuntimeError, match="undeclared values"):
        orchestrator.run()


def test_iteration_without_outcome_fails(tmp_path: Path) -> None:
    log = Log()
    recipe = Recipe(
        method="toy",
        start=(SeedDevelopment(),),
        iteration=(Step("decide", "gate", log, provides=frozenset({"outcome"})),),
        final=BestSeed(),
    )
    orchestrator, _, _ = _orchestrator(tmp_path, recipe)
    with pytest.raises(RuntimeError, match="ended without an outcome"):
        orchestrator.run()


def test_budget_check_stops_before_an_iteration(tmp_path: Path) -> None:
    log = Log()
    orchestrator, store, _ = _orchestrator(tmp_path, _recipe(log), max_iterations=5, max_rollouts=1)

    result = orchestrator.run()

    assert result.iterations == 0
    assert not store.events_of_type("IterationStarted")
    assert log.entries == []


def _rollout_spending_run(tmp_path: Path, hook=None):
    # Seed development spends the first of two rollouts; iteration 0's deferred work spends the second.
    log = Log()
    orchestrator, store, _ = _orchestrator(
        tmp_path, _recipe(log, deferred=True, deferred_spends_rollout=True), max_iterations=2, max_rollouts=2, hook=hook
    )
    return orchestrator, store, log


def test_budget_check_sees_rollouts_spent_by_deferred_work(tmp_path: Path) -> None:
    orchestrator, store, log = _rollout_spending_run(tmp_path)

    result = orchestrator.run()

    assert result.iterations == 1
    assert [event.payload["iteration"] for event in store.events_of_type("IterationStarted")] == [0]
    assert log.entries[-1] == "deferred:0"
    assert len(store.events_of_type("EvaluationAttemptStarted")) == 2


def test_interruption_after_deferred_work_admits_the_same_iterations(tmp_path: Path) -> None:
    class Stop(RuntimeError):
        pass

    def stop_after_deferred_work(event) -> None:
        if event.event_type == "DeferredWorkCompleted":
            raise Stop

    uninterrupted, _, _ = _rollout_spending_run(tmp_path / "uninterrupted")
    expected = uninterrupted.run()

    first, _, _ = _rollout_spending_run(tmp_path / "interrupted", hook=stop_after_deferred_work)
    with pytest.raises(Stop):
        first.run()
    resumed, store, _ = _rollout_spending_run(tmp_path / "interrupted")
    result = resumed.run()

    assert store.events_of_type("RunResumed")
    assert result.iterations == expected.iterations == 1
    assert len(store.events_of_type("EvaluationAttemptStarted")) == 2


def test_resume_skips_completed_iterations_without_repeating_paid_work(tmp_path: Path) -> None:
    class Stop(RuntimeError):
        pass

    def stop_after_first_iteration(event) -> None:
        if event.event_type == "IterationCompleted" and event.payload["iteration"] == 0:
            raise Stop

    log = Log()
    first, store, ledger = _orchestrator(tmp_path, _recipe(log), hook=stop_after_first_iteration)
    with pytest.raises(Stop):
        first.run()

    resumed_log = Log()
    resumed, store, ledger = _orchestrator(tmp_path, _recipe(resumed_log))
    result = resumed.run()

    assert resumed_log.entries == ["step:pick:1", "step:decide:1", "step:after:1", "state:recorder:1:declined"]
    assert store.events_of_type("RunResumed")
    assert result.iterations == 2
    rollouts = [entry["key"] for entry in ledger.entries() if entry["kind"] == "rollout"]
    assert len(rollouts) == len(set(rollouts)) == 1


def test_completed_run_returns_the_recorded_result(tmp_path: Path) -> None:
    log = Log()
    orchestrator, _, _ = _orchestrator(tmp_path, _recipe(log))
    first = orchestrator.run()
    again, _, _ = _orchestrator(tmp_path, _recipe(Log()))
    assert again.run() == first


@pytest.mark.parametrize(
    ("field_name", "value"),
    [("selected_candidate_id", None), ("selected_candidate_id", ""), ("run_id", None), ("run_id", 7)],
)
def test_completed_run_rejects_a_result_without_identifiers(tmp_path: Path, field_name: str, value: object) -> None:
    orchestrator, store, _ = _orchestrator(tmp_path, _recipe(Log()))
    orchestrator.run()
    result = dict(store.read_json("result.json"))
    if value is None:
        del result[field_name]
    else:
        result[field_name] = value
    store.write_json("result.json", result, kind="result")
    again, _, _ = _orchestrator(tmp_path, _recipe(Log()))
    with pytest.raises(TypeError, match=field_name):
        again.run()


def test_outcome_label_must_match_acceptance(tmp_path: Path) -> None:
    store, scenario, _, _ = _fixture(tmp_path)
    seed = scenario.harness_space.seed()
    with pytest.raises(ValueError, match="Only an accepted iteration"):
        Outcome(label="accepted", accepted=False, resulting_candidate=seed)
    with pytest.raises(ValueError, match="Only an accepted iteration"):
        Outcome(label="declined", accepted=True, resulting_candidate=seed)
