"""The orchestrator runs any recipe through the same lifecycle. These tests use toy components only."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from autosaddler.v3.core.domain import canonical_json, sha256_digest
from autosaddler.v3.core.policies import BudgetPolicy
from autosaddler.v3.core.ports import CompositionPlan
from autosaddler.v3.core.serde import record
from autosaddler.v3.orchestrator import FinalChoice, Iteration, Orchestrator, Outcome, Recipe, RecipeError, Services
from autosaddler.v3.orchestrator.recipe import adapt_scenario, uses_prompt_overlay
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


# --- recipe extensions: session kinds, prompt overlays, chained deferred work ------------------------------------


@pytest.mark.parametrize(
    ("timeouts", "message"),
    [
        ({"reflect": 5.0}, "redefines base session kinds"),
        ({"toy_kind": 0}, "need positive, finite timeouts"),
        ({"toy_kind": True}, "need positive, finite timeouts"),
        ({"toy_kind": float("nan")}, "need positive, finite timeouts"),
        ({"toy_kind": float("inf")}, "need positive, finite timeouts"),
    ],
)
def test_recipe_session_kinds_are_checked(timeouts, message: str) -> None:
    recipe = dataclasses.replace(_recipe(Log()), session_timeouts=timeouts)
    with pytest.raises(RecipeError, match=message):
        recipe.validate()


def test_recipe_extensions_are_described_only_when_used() -> None:
    plain = _recipe(Log()).describe()
    assert "session_kinds" not in plain and "prompt_overlay" not in plain

    extended = dataclasses.replace(
        _recipe(Log()), session_timeouts={"toy_kind": 3.0}, prompt_overlay=TaggingOverlay()
    ).describe()
    assert extended["session_kinds"] == ["toy_kind"]
    assert extended["prompt_overlay"] == "tagging"


def test_recipe_session_kinds_cannot_override_configured_timeouts(tmp_path: Path) -> None:
    recipe = dataclasses.replace(_recipe(Log()), session_timeouts={"toy_kind": 3.0})
    store, scenario, provider, _ = _fixture(tmp_path)
    with pytest.raises(ValueError, match="already have configured timeouts"):
        Orchestrator(
            store=store,
            scenario=scenario,
            provider=provider,
            recipe=recipe,
            budget=BudgetPolicy(max_rollouts=100, max_iterations=1),
            session_timeouts={**TIMEOUTS, "toy_kind": 1.0},
        )


@dataclass
class TaggingOverlay:
    name: str = "tagging"
    wrapped: list = field(default_factory=list)

    def wrap(self, prompt_pack, store):
        self.wrapped.append((prompt_pack, store))
        return ("tagged", prompt_pack)


def test_prompt_overlay_wraps_the_prompt_pack_every_component_sees(tmp_path: Path) -> None:
    overlay = TaggingOverlay()
    recipe = dataclasses.replace(_recipe(Log()), prompt_overlay=overlay)
    store, scenario, provider, _ = _fixture(tmp_path)

    orchestrator = Orchestrator(
        store=store,
        scenario=scenario,
        provider=provider,
        recipe=recipe,
        budget=BudgetPolicy(max_rollouts=100, max_iterations=1),
        session_timeouts=TIMEOUTS,
    )

    assert overlay.wrapped == [(scenario.prompt_pack, store)]
    assert orchestrator.services.scenario.prompt_pack == ("tagged", scenario.prompt_pack)


@dataclass
class ChainedDeferred:
    """Schedules ``first`` work each iteration; ``first`` schedules ``second`` work before it completes."""

    log: Log
    name: str = "chained"
    requires: frozenset[str] = frozenset()
    deferred_handlers: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Declared in this order: every pending ``first`` runs before any ``second``.
        self.deferred_handlers = {"first": self._first, "second": self._second}

    async def update(self, iteration: Iteration, services: Services) -> None:
        self._schedule(services, "first", iteration.number, services.op("iteration", iteration.number, "first"))

    def _schedule(self, services: Services, kind: str, number: int, operation: str) -> None:
        obligation_id = sha256_digest(canonical_json({"iteration": number, "kind": kind}))
        services.store.append(
            "DeferredWorkScheduled",
            operation,
            {"obligation_id": obligation_id, "owning_iteration": number, "session_kind": kind},
        )

    async def _first(self, obligation_id, obligation, services: Services) -> None:
        number = int(obligation["owning_iteration"])
        self.log.entries.append(f"first:{number}")
        self._schedule(services, "second", number, services.op("deferred", obligation_id, "schedule"))
        services.store.append(
            "DeferredWorkCompleted", services.op("deferred", obligation_id, "complete"), {"obligation_id": obligation_id}
        )

    async def _second(self, obligation_id, obligation, services: Services) -> None:
        self.log.entries.append(f"second:{obligation['owning_iteration']}")
        services.store.append(
            "DeferredWorkCompleted", services.op("deferred", obligation_id, "complete"), {"obligation_id": obligation_id}
        )


def test_deferred_work_scheduled_by_deferred_work_runs_in_the_same_drain(tmp_path: Path) -> None:
    log = Log()
    recipe = dataclasses.replace(_recipe(log), state=(ChainedDeferred(log),))
    orchestrator, _, _ = _orchestrator(tmp_path, recipe)

    orchestrator.run()

    assert [entry for entry in log.entries if entry.startswith(("first", "second", "step:pick"))] == [
        "step:pick:0",
        "first:0",
        "second:0",
        "step:pick:1",
        "first:1",
        "second:1",
    ]


@dataclass
class EndlessDeferred(ChainedDeferred):
    """``first`` schedules ``second``, which schedules ``first`` again: the deferred work never settles."""

    name: str = "endless"

    async def _second(self, obligation_id, obligation, services: Services) -> None:
        number = int(obligation["owning_iteration"]) + 1
        self._schedule(services, "first", number, services.op("deferred", obligation_id, "schedule"))
        services.store.append(
            "DeferredWorkCompleted", services.op("deferred", obligation_id, "complete"), {"obligation_id": obligation_id}
        )


def test_deferred_work_that_keeps_scheduling_more_work_stops_the_run(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("autosaddler.v3.orchestrator.orchestrator._MAX_DEFERRED_PER_DRAIN", 7)
    log = Log()
    recipe = dataclasses.replace(_recipe(log), state=(EndlessDeferred(log),))
    orchestrator, store, _ = _orchestrator(tmp_path, recipe, max_iterations=2)

    with pytest.raises(RuntimeError, match="did not settle after 7 obligations"):
        orchestrator.run()
    assert len(store.events_of_type("DeferredWorkCompleted")) == 7
    assert store.events_of_type("RunFailed")


def test_deferred_work_that_never_settles_stops_again_on_resume(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("autosaddler.v3.orchestrator.orchestrator._MAX_DEFERRED_PER_DRAIN", 7)
    log = Log()
    recipe = dataclasses.replace(_recipe(log), state=(EndlessDeferred(log),))
    orchestrator, store, _ = _orchestrator(tmp_path, recipe, max_iterations=2)
    with pytest.raises(RuntimeError, match="did not settle after 7 obligations"):
        orchestrator.run()

    # The bound counts the obligations already settled since the last iteration, so a resume adds none.
    resumed, store, _ = _orchestrator(tmp_path, recipe, max_iterations=2)
    with pytest.raises(RuntimeError, match="did not settle after 7 obligations"):
        resumed.run()
    assert len(store.events_of_type("DeferredWorkCompleted")) == 7
    assert len(store.events_of_type("RunFailed")) == 2


def test_an_orchestrator_built_directly_refuses_components_for_another_method(tmp_path: Path) -> None:
    store, scenario, provider, _ = _fixture(tmp_path)
    with pytest.raises(ValueError, match="runs only with method 'other', not 'toy'"):
        Orchestrator(
            store=store,
            scenario=dataclasses.replace(scenario, required_method="other"),
            provider=provider,
            recipe=_recipe(Log()),
            budget=BudgetPolicy(max_rollouts=100, max_iterations=1),
            session_timeouts=TIMEOUTS,
        )


def test_deferred_handler_must_settle_its_obligation(tmp_path: Path) -> None:
    log = Log()
    recorder = StateRecorder("recorder", log, schedule_deferred=True)

    async def forgetful(obligation_id, obligation, services) -> None:
        log.entries.append("forgot")

    recorder.deferred_handlers = {"toy": forgetful}
    recipe = dataclasses.replace(_recipe(log), state=(recorder,))
    orchestrator, store, _ = _orchestrator(tmp_path, recipe)

    with pytest.raises(RuntimeError, match="neither completed nor abandoned"):
        orchestrator.run()


# --- iteration and result details ---------------------------------------------------------------------------------


def _with_step(base: Recipe, step: Step) -> Recipe:
    return dataclasses.replace(base, iteration=(*base.iteration, step))


def _details_step(log: Log, details: dict) -> Step:
    def add(iteration: Iteration, services: Services) -> None:
        iteration.add_details(details)

    return Step("details", "development", log, requires=frozenset({"working"}), action=add)


def test_iteration_details_are_recorded_with_the_completion(tmp_path: Path) -> None:
    log = Log()
    recipe = _with_step(_recipe(log), _details_step(log, {"archive_size": 1}))
    orchestrator, store, _ = _orchestrator(tmp_path, recipe, max_iterations=1)
    orchestrator.run()
    assert store.events_of_type("IterationCompleted")[0].payload["archive_size"] == 1


def test_iteration_details_cannot_override_reserved_fields(tmp_path: Path) -> None:
    log = Log()
    recipe = _with_step(_recipe(log), _details_step(log, {"outcome": "forged"}))
    orchestrator, _, _ = _orchestrator(tmp_path, recipe, max_iterations=1)
    with pytest.raises(ValueError, match="reserved fields"):
        orchestrator.run()


def _accept_seed_after_a_child(*, from_state: bool):
    """Evaluates the seed and a new child, then accepts and carries forward the seed (an optimizer state's choice)."""

    def action(iteration: Iteration, services: Services) -> None:
        state = services.state()
        seed = state.candidates[state.accepted_candidate_ids[0]]
        child = services.scenario.harness_space.compose(
            CompositionPlan(
                parents=(seed.candidate_id,),
                selections={},
                overrides={"instruction": f"child-{iteration.number}"},
                rationale="toy",
            )
        )
        services.store.append(
            "CandidateFinalized",
            services.op("iteration", iteration.number, "candidate"),
            {"iteration": iteration.number, "candidate": record(child)},
        )
        iteration.record_evaluated(seed)
        iteration.record_evaluated(child)
        iteration.finish(
            Outcome(label="accepted", accepted=True, resulting_candidate=seed, resulting_from_state=from_state)
        )

    return action


@pytest.mark.parametrize("from_state", [False, True])
def test_an_accepted_iteration_carries_forward_another_candidate_only_from_the_state(
    tmp_path: Path, from_state: bool
) -> None:
    log = Log()
    pick, _, after = _recipe(log).iteration
    decide = Step(
        "decide",
        "gate",
        log,
        requires=frozenset({"working"}),
        provides=frozenset({"outcome"}),
        action=_accept_seed_after_a_child(from_state=from_state),
    )
    recipe = dataclasses.replace(_recipe(log), iteration=(pick, decide, after))
    orchestrator, store, _ = _orchestrator(tmp_path, recipe, max_iterations=1)

    if not from_state:
        with pytest.raises(ValueError, match="must carry forward its final evaluated candidate"):
            orchestrator.run()
        return
    orchestrator.run()
    completed = store.events_of_type("IterationCompleted")[0].payload
    seed_id = store.events_of_type("RunStarted")[0].payload["seed_candidate"]["candidate_id"]
    child_id = store.events_of_type("CandidateFinalized")[0].payload["candidate"]["candidate_id"]
    assert completed["accepted"] is True
    assert completed["resulting_candidate_id"] == seed_id
    assert completed["evaluated_candidate_ids"] == [seed_id, child_id]


def test_iteration_details_are_set_once() -> None:
    iteration = Iteration(0)
    iteration.add_details({"a": 1})
    with pytest.raises(ValueError, match="already set"):
        iteration.add_details({"a": 2})


@dataclass
class SeedWithDetails(BestSeed):
    name: str = "best_seed_with_details"

    def select(self, services: Services) -> FinalChoice:
        choice = super().select(services)
        return dataclasses.replace(choice, result_details={"archive_candidate_ids": [choice.candidate.candidate_id]})


def test_final_choice_details_are_recorded_in_the_result(tmp_path: Path) -> None:
    recipe = dataclasses.replace(_recipe(Log()), final=SeedWithDetails())
    orchestrator, store, _ = _orchestrator(tmp_path, recipe, max_iterations=1)
    result = orchestrator.run()
    expected = [result.selected_candidate_id]
    assert store.read_json("result.json")["archive_candidate_ids"] == expected
    assert store.events_of_type("RunCompleted")[-1].payload["archive_candidate_ids"] == expected


@dataclass
class ForgingSelection(BestSeed):
    name: str = "forging"
    field_name: str = "run_id"

    def select(self, services: Services) -> FinalChoice:
        choice = super().select(services)
        return dataclasses.replace(choice, result_details={self.field_name: "forged"})


# result.json's fields, and those RunCompleted adds to them.
@pytest.mark.parametrize("field_name", ["run_id", "selected_candidate_id", "run_invocation_id", "wall_seconds"])
def test_final_choice_details_cannot_override_result_fields(tmp_path: Path, field_name: str) -> None:
    recipe = dataclasses.replace(_recipe(Log()), final=ForgingSelection(field_name=field_name))
    orchestrator, _, _ = _orchestrator(tmp_path, recipe, max_iterations=1)
    with pytest.raises(ValueError, match="override result fields"):
        orchestrator.run()


# --- recorded session kinds -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("session_kinds", "timeouts", "message"),
    [
        (("prepare", "reflect"), {}, "without timeouts"),
        (("reflect",), {"prepare": 5.0}, "does not record"),
        (("prepare", "prepare"), {"prepare": 5.0}, "repeats"),
    ],
)
def test_recorded_session_kinds_must_match_the_recipe(session_kinds, timeouts, message: str) -> None:
    recipe = dataclasses.replace(_recipe(Log()), session_kinds=session_kinds, session_timeouts=timeouts)
    with pytest.raises(RecipeError, match=message):
        recipe.validate()


def test_recorded_session_kinds_may_omit_unused_base_kinds() -> None:
    recipe = dataclasses.replace(
        _recipe(Log()), session_kinds=("prepare", "diagnose_patch", "reflect"), session_timeouts={"prepare": 5.0}
    )
    recipe.validate()


# --- scenario variants: a plugin's own components for a method ----------------------------------------------------


@dataclass
class VariantLog:
    calls: list = field(default_factory=list)


def _with_variant(scenario, log: VariantLog, *, for_method: str = "toy"):
    """The scenario with a variant for ``for_method`` whose prompt pack and provenance record the method's support."""

    def variant(method, support):
        log.calls.append((method, support))
        if method != for_method:
            return None
        return dataclasses.replace(
            scenario,
            prompt_pack=("variant", support),
            resolved_entities={**scenario.resolved_entities, "resolved/variant.json": {"support": str(support)}},
        )

    return dataclasses.replace(scenario, method_variant=variant)


def test_a_scenario_variant_replaces_the_components_for_its_method(tmp_path: Path) -> None:
    store, scenario, provider, _ = _fixture(tmp_path)
    log = VariantLog()
    overlay = TaggingOverlay()
    recipe = dataclasses.replace(_recipe(Log()), method_support="support", prompt_overlay=overlay)

    adapted = adapt_scenario(_with_variant(scenario, log), recipe)

    assert log.calls == [("toy", "support")]
    assert adapted.method == "toy" and adapted.method_variant is None
    assert adapted.prompt_pack == ("variant", "support")
    assert adapted.resolved_entities["resolved/variant.json"] == {"support": "support"}
    # Idempotent: the registry and the orchestrator both adapt, the variant is built once.
    assert adapt_scenario(adapted, recipe) is adapted
    assert not uses_prompt_overlay(adapted, recipe)

    orchestrator = Orchestrator(
        store=store,
        scenario=adapted,
        provider=provider,
        recipe=recipe,
        budget=BudgetPolicy(max_rollouts=100, max_iterations=1),
        session_timeouts=TIMEOUTS,
    )
    # The variant renders the method's sessions itself: the method's prompt overlay does not wrap it.
    assert overlay.wrapped == []
    assert orchestrator.services.scenario.prompt_pack == ("variant", "support")
    assert log.calls == [("toy", "support")]


def test_without_a_variant_for_the_method_the_components_and_the_prompt_overlay_apply(tmp_path: Path) -> None:
    store, scenario, provider, _ = _fixture(tmp_path)
    log = VariantLog()
    overlay = TaggingOverlay()
    with_variant = _with_variant(scenario, log, for_method="other")

    # A variant for another method keeps the components; the variant is asked once.
    recipe = dataclasses.replace(_recipe(Log()), method_support="support", prompt_overlay=overlay)
    declined = adapt_scenario(with_variant, recipe)
    assert declined == dataclasses.replace(with_variant, method_variant=None) and declined.method is None
    assert adapt_scenario(declined, recipe) is declined
    assert log.calls == [("toy", "support")]
    assert uses_prompt_overlay(declined, recipe)

    # A recipe without method_support never asks for a variant.
    plain = dataclasses.replace(_recipe(Log()), prompt_overlay=overlay)
    assert adapt_scenario(with_variant, plain) is with_variant
    assert log.calls == [("toy", "support")]

    orchestrator = Orchestrator(
        store=store,
        scenario=with_variant,
        provider=provider,
        recipe=recipe,
        budget=BudgetPolicy(max_rollouts=100, max_iterations=1),
        session_timeouts=TIMEOUTS,
    )
    assert overlay.wrapped == [(scenario.prompt_pack, store)]
    assert orchestrator.services.scenario.prompt_pack == ("tagged", scenario.prompt_pack)
