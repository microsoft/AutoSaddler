"""The Optimization Orchestrator runs any recipe: order, budget, resume and recording.

It contains no method-specific logic. Every iteration goes through the same lifecycle:

1. Run deferred work owned by state components (for example reflection). It runs before the budget check because
   it may spend rollouts. Deferred work runs until none is pending, including work that other deferred work
   schedules; kinds run in the order the recipe's state components declare their handlers, then by obligation ID.
   Deferred work that keeps scheduling more stops the run instead of running forever.
2. Start the iteration (budget check; a recipe may resume an iteration that started before an interruption).
3. Run the recipe's steps. A step may end the iteration early; the remaining steps are skipped.
4. Finalize the outcome.
5. Update the optimizer state (always, including after an early exit).
6. Record and checkpoint the iteration.

Every step records its results under deterministic operation IDs, so a resumed run continues where it stopped.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from uuid import uuid4

from autosaddler.v3.core.domain import JsonValue
from autosaddler.v3.core.events import ITERATION_COMPLETION_SCHEMA_VERSION, RunEvent, operation_id
from autosaddler.v3.core.policies import BudgetPolicy
from autosaddler.v3.core.ports import AgentProvider, ScenarioComponents
from autosaddler.v3.core.run_state import RunState
from autosaddler.v3.core.serde import record
from autosaddler.v3.foundation.evaluations import EvaluationRunner
from autosaddler.v3.foundation.sessions import SessionRunner
from autosaddler.v3.orchestrator.context import Iteration, Outcome, Services
from autosaddler.v3.orchestrator.recipe import OUTCOME_SLOT, Recipe, adapt_scenario, uses_prompt_overlay
from autosaddler.v3.storage.local import LocalRunStore

_RESERVED_COMPLETION_FIELDS = frozenset(
    {
        "schema_version",
        "iteration",
        "resulting_candidate_id",
        "evaluated_candidate_ids",
        "accepted",
        "outcome",
        "wall_seconds",
    }
)

# Fields RunCompleted adds to the run's result; a final selection's result details may not set them either.
_RUN_COMPLETION_FIELDS = frozenset({"run_invocation_id", "wall_seconds"})
# Deferred work one drain may run. Deferred work may schedule more, but each iteration schedules only a few
# obligations; a drain that reaches this has handlers that keep scheduling each other.
_MAX_DEFERRED_PER_DRAIN = 1_000
_DEFERRED_SETTLED = frozenset({"DeferredWorkCompleted", "DeferredWorkAbandoned"})


def _deferred_settled_since_last_iteration(events: Sequence[RunEvent]) -> int:
    """The deferred obligations settled after the last ``IterationCompleted`` (or from the start of the run)."""
    settled = 0
    for event in reversed(events):
        if event.event_type == "IterationCompleted":
            break
        if event.event_type in _DEFERRED_SETTLED:
            settled += 1
    return settled


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    run_id: str
    selected_candidate_id: str
    development_score: float
    iterations: int


class Orchestrator:
    def __init__(
        self,
        *,
        store: LocalRunStore,
        scenario: ScenarioComponents,
        provider: AgentProvider,
        recipe: Recipe,
        budget: BudgetPolicy,
        session_timeouts: Mapping[str, float],
        session_retries: int = 2,
        session_retry_backoff_seconds: float = 0.0,
    ) -> None:
        recipe.validate()
        overlapping = sorted(recipe.session_timeouts.keys() & session_timeouts.keys())
        if overlapping:
            raise ValueError(f"Recipe session kinds already have configured timeouts: {overlapping}")
        scenario = adapt_scenario(scenario, recipe)
        if recipe.prompt_overlay is not None and uses_prompt_overlay(scenario, recipe):
            # The wrapped components are adapted to the method, so an orchestrator given them (a runtime's
            # components) does not wrap them again.
            scenario = replace(
                scenario,
                prompt_pack=recipe.prompt_overlay.wrap(scenario.prompt_pack, store),
                method=recipe.method,
            )
        self.store = store
        if recipe.store_projection is not None and store.projection_extension is not recipe.store_projection:
            store.projection_extension = recipe.store_projection
            # A store initialized without the recipe's extension (not by ``build_runtime``) wrote its projections
            # without it; a completed run is not appended to again, so rewrite them now.
            store.refresh_projections()
        self.scenario = scenario
        self.provider = provider
        self.recipe = recipe
        self.budget = budget
        self.run_invocation_id = uuid4().hex
        self.services = Services(
            store=store,
            scenario=scenario,
            sessions=SessionRunner(
                store=store,
                provider=provider,
                harness_space=scenario.harness_space,
                run_invocation_id=self.run_invocation_id,
                timeouts={**session_timeouts, **recipe.session_timeouts},
                retries=session_retries,
                retry_backoff_seconds=session_retry_backoff_seconds,
            ),
            evaluations=EvaluationRunner(
                store=store,
                evaluator=scenario.evaluator,
                repetitions=scenario.evaluation_repetitions,
                run_invocation_id=self.run_invocation_id,
            ),
        )
        self._deferred_handlers = recipe.deferred_handlers()
        self._iteration_started_at: dict[int, float] = {}

    def run(self) -> OptimizationResult:
        return asyncio.run(self.optimize())

    async def optimize(self) -> OptimizationResult:
        self._run_invocation_started_at = time.monotonic()
        try:
            return await self._optimize()
        except asyncio.CancelledError as error:
            self.store.append(
                "RunInterrupted",
                operation_id(self.store.run_id, "run", self.run_invocation_id, "interrupted"),
                {
                    "run_invocation_id": self.run_invocation_id,
                    "wall_seconds": self._run_wall_seconds(),
                    "error_type": type(error).__name__,
                },
            )
            raise
        except Exception as error:
            if self.store.transition_hook_error is error:
                raise
            self.store.append(
                "RunFailed",
                operation_id(self.store.run_id, "run", self.run_invocation_id, "failed"),
                {
                    "run_invocation_id": self.run_invocation_id,
                    "wall_seconds": self._run_wall_seconds(),
                    "error_type": type(error).__name__,
                    "error": str(error)[:2_000],
                },
            )
            raise

    async def _optimize(self) -> OptimizationResult:
        state = self._state()
        if state.run_completed:
            return self._load_result()
        if state.candidates:
            self.store.validate_integrity()
            prior_sequence = self.store.events()[-1].sequence
            self.store.append(
                "RunResumed",
                operation_id(self.store.run_id, "resume", prior_sequence + 1),
                {"prior_sequence": prior_sequence, "run_invocation_id": self.run_invocation_id},
            )
        else:
            seed = self.scenario.harness_space.seed()
            self.store.append(
                "RunStarted",
                operation_id(self.store.run_id, "run", "start"),
                {
                    "scenario": {"name": self.scenario.name, "version": self.scenario.version},
                    "seed_candidate": record(seed),
                    "run_invocation_id": self.run_invocation_id,
                },
            )

        for step in self.recipe.start:
            await step.run(self.services)

        for number in range(self.budget.max_iterations):
            # 1. Deferred work from earlier iterations. It may spend rollouts, so it runs before the budget check;
            #    otherwise an interrupted run would admit a different number of iterations than an uninterrupted one.
            if number > 0:
                await self._drain_deferred()
            # 2. Start the iteration: budget check.
            state = self._state()
            counted = self.budget.counted_rollouts(
                attempted_rollouts=state.attempted_rollouts,
                development_rollouts=state.development_rollouts,
            )
            started = self.recipe.resume_started_iterations and self.store.find(
                "IterationStarted", operation_id(self.store.run_id, "iteration", number)
            )
            if not started and not self.budget.allows_iteration(iteration=number, attempted_rollouts=counted):
                break
            if self.store.find("IterationCompleted", operation_id(self.store.run_id, "iteration", number)):
                continue
            await self._run_iteration(number)

        await self._drain_deferred()
        if self._state().pending_obligations:
            raise RuntimeError("Optimization cannot complete with pending deferred work")
        return self._complete_run()

    async def _run_iteration(self, number: int) -> None:
        self._iteration_started_at[number] = time.monotonic()
        started_operation = operation_id(self.store.run_id, "iteration", number)
        if self.store.find("IterationStarted", started_operation) is None:
            details = self.recipe.iteration_started_details
            self.store.append(
                "IterationStarted",
                started_operation,
                {"iteration": number, **(details(self.services) if details is not None else {})},
            )
        iteration = Iteration(number)

        # 3. The recipe's steps, in order, until one ends the iteration early.
        for step in self.recipe.iteration:
            before = iteration.produced()
            await step.run(iteration, self.services)
            # Any step may end the iteration early, which sets the outcome even if the step does not declare it.
            allowed = step.provides | ({OUTCOME_SLOT} if iteration.early_exit else set())
            unexpected = sorted(iteration.produced() - before - allowed)
            if unexpected:
                raise RuntimeError(f"Step {step.name!r} produced undeclared values: {unexpected}")
            if iteration.early_exit:
                break

        # 4. Finalize the outcome.
        outcome = iteration.outcome
        if outcome is None:
            raise RuntimeError(f"Iteration {number} ended without an outcome")

        # 5. Update the optimizer state.
        for component in self.recipe.state:
            await component.update(iteration, self.services)

        # 6. Record and checkpoint.
        self._record_completion(iteration, outcome)

    def _record_completion(self, iteration: Iteration, outcome: Outcome) -> None:
        evaluated_ids = [candidate.candidate_id for candidate in iteration.evaluated]
        if not evaluated_ids or len(set(evaluated_ids)) != len(evaluated_ids):
            raise ValueError("Iteration completion requires unique evaluated candidate IDs")
        state = self._state()
        if outcome.resulting_candidate.candidate_id not in state.accepted_candidate_ids:
            raise ValueError("Iteration resulting candidate must be present in accepted state")
        unknown = sorted(set(evaluated_ids) - state.candidates.keys())
        if unknown:
            raise ValueError(f"Iteration evaluated candidates are unknown: {unknown}")
        if (
            outcome.accepted
            and not outcome.resulting_from_state
            and outcome.resulting_candidate.candidate_id != evaluated_ids[-1]
        ):
            raise ValueError("An accepted iteration must carry forward its final evaluated candidate")
        overlap = sorted(outcome.details.keys() & iteration.details.keys())
        if overlap:
            raise ValueError(f"Iteration completion details are set twice: {overlap}")
        extra = {**outcome.details, **iteration.details}
        conflicts = sorted(_RESERVED_COMPLETION_FIELDS & extra.keys())
        if conflicts:
            raise ValueError(f"Iteration completion details override reserved fields: {conflicts}")
        self.store.append(
            "IterationCompleted",
            operation_id(self.store.run_id, "iteration", iteration.number),
            {
                "schema_version": ITERATION_COMPLETION_SCHEMA_VERSION,
                "iteration": iteration.number,
                "resulting_candidate_id": outcome.resulting_candidate.candidate_id,
                "evaluated_candidate_ids": evaluated_ids,
                "accepted": outcome.accepted,
                "outcome": outcome.label,
                "wall_seconds": self._iteration_wall_seconds(iteration.number),
                **extra,
            },
        )

    async def _drain_deferred(self) -> None:
        order = {kind: position for position, kind in enumerate(self._deferred_handlers)}
        # Counted from the log since the last completed iteration, so the bound also holds across resumes: a run
        # that stopped at the bound stops again on resume instead of running another batch of obligations.
        handled = _deferred_settled_since_last_iteration(self.store.events())
        while pending := self._state().pending_obligations:
            if handled >= _MAX_DEFERRED_PER_DRAIN:
                raise RuntimeError(
                    f"Deferred work did not settle after {handled} obligations: deferred handlers keep scheduling "
                    f"more work (pending kinds: {sorted({str(item.get('session_kind', '')) for item in pending.values()})})"
                )
            handled += 1
            for obligation in pending.values():
                kind = str(obligation.get("session_kind", ""))
                if kind not in order:
                    raise ValueError(f"Unknown deferred session kind: {kind}")
            obligation_id, obligation = min(
                pending.items(), key=lambda item: (order[str(item[1].get("session_kind", ""))], item[0])
            )
            await self._deferred_handlers[str(obligation.get("session_kind", ""))](
                obligation_id, obligation, self.services
            )
            if obligation_id in self._state().pending_obligations:
                raise RuntimeError(f"Deferred work {obligation_id} was neither completed nor abandoned")

    def _complete_run(self) -> OptimizationResult:
        finalization_started = time.monotonic()
        choice = self.recipe.final.select(self.services)
        self.store.append(
            "BestCandidateSelected",
            operation_id(self.store.run_id, "best-candidate"),
            {
                "candidate_id": choice.candidate.candidate_id,
                "evaluation_id": choice.evaluation.evaluation_id,
                "development_aggregate": choice.evaluation.aggregate_score,
            },
        )
        result = OptimizationResult(
            run_id=self.store.run_id,
            selected_candidate_id=choice.candidate.candidate_id,
            development_score=choice.score,
            iterations=len(self.store.events_of_type("IterationStarted")),
        )
        result_record = record(result)
        conflicts = sorted((result_record.keys() | _RUN_COMPLETION_FIELDS) & choice.result_details.keys())
        if conflicts:
            raise ValueError(f"Final selection details override result fields: {conflicts}")
        result_record.update(record(dict(choice.result_details)))
        self.store.write_json("result.json", result_record, kind="optimization-result")
        optimization_operation = operation_id(self.store.run_id, "optimization", "complete")
        if self.store.find("OptimizationCompleted", optimization_operation) is None:
            self.store.append(
                "OptimizationCompleted",
                optimization_operation,
                {
                    "candidate_id": choice.candidate.candidate_id,
                    "wall_seconds": time.monotonic() - finalization_started,
                },
            )
        self.store.append(
            "RunCompleted",
            operation_id(self.store.run_id, "run", "complete"),
            {
                **result_record,
                "run_invocation_id": self.run_invocation_id,
                "wall_seconds": self._run_wall_seconds(),
            },
        )
        return result

    def _iteration_wall_seconds(self, number: int) -> float:
        started = self._iteration_started_at.get(number)
        if started is None:
            raise RuntimeError(f"Iteration {number} has no monotonic start time")
        return time.monotonic() - started

    def _run_wall_seconds(self) -> float:
        started = getattr(self, "_run_invocation_started_at", None)
        if not isinstance(started, float):
            raise RuntimeError("Run invocation has no monotonic start time")
        return time.monotonic() - started

    def _state(self) -> RunState:
        return RunState.replay(self.store.events())

    def _load_result(self) -> OptimizationResult:
        value = self.store.read_json("result.json")
        if not isinstance(value, Mapping):
            raise TypeError("Optimization result must be an object")
        return OptimizationResult(
            run_id=_non_empty_string(value.get("run_id"), "run_id"),
            selected_candidate_id=_non_empty_string(value.get("selected_candidate_id"), "selected_candidate_id"),
            development_score=float(_number(value.get("development_score"))),
            iterations=int(_number(value.get("iterations"))),
        )


def _non_empty_string(value: JsonValue | object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"Optimization result {label} must be a non-empty string")
    return value


def _number(value: JsonValue | object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Optimization result fields must be numbers")
    return value
