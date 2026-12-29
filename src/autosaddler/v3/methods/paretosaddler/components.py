"""ParetoSaddler's own components: the archive of quality-cost trade-offs and the steps that use it.

Slots added to the shared ones (see ``components.shared``):

* ``preparation``: the preparation record of this iteration (``None`` in the first iteration)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

from autosaddler.v3.components.shared import (
    MinibatchRun,
    _mutation_requested,
    _parent_ids,
    _verdict,
    selection_failure_reason,
)
from autosaddler.v3.core.domain import Candidate, Evaluation, JsonValue, PatchVerdict
from autosaddler.v3.core.events import RunEvent
from autosaddler.v3.core.policies import DevelopmentDecision, FullOnAcceptDevelopment
from autosaddler.v3.core.ports import CompositionPlan, MutationContext
from autosaddler.v3.core.run_state import RunState
from autosaddler.v3.core.serde import candidate_from, record
from autosaddler.v3.foundation.sessions import ModifiedPreparationFailure, SessionRetriesExhausted
from autosaddler.v3.methods.paretosaddler.cost import Pricing, observation_costs
from autosaddler.v3.methods.paretosaddler.screen import (
    PARETO_DECISION_SCHEMA_VERSION,
    ParetoScreenParameters,
    mean_cost,
    objective_runs,
    pareto_front,
    screen,
)
from autosaddler.v3.orchestrator.context import Iteration, Outcome, Services
from autosaddler.v3.orchestrator.recipe import FinalChoice
from autosaddler.v3.prompting.models import SessionResult
from autosaddler.v3.storage.local import LocalRunStore

ARCHIVE_NAMESPACE = "autosaddler.pareto.archive"
PREPARATION_NAMESPACE = "autosaddler.preparation"
PREPARATION_SCHEMA_VERSION = "autosaddler-preparation/v1"
PREPARATION_KIND = "prepare"
FINAL_SELECTIONS = ("pareto", "score", "cost")


# --- archive ----------------------------------------------------------------------------------------------------


def archive_operation(services: Services, iteration: int | None) -> str:
    """The seed archive (``None``) or the archive update of an iteration."""
    if iteration is None:
        return services.op("seed", "development", "archive")
    return services.op("iteration", iteration, "archive")


def archive_events(events: Sequence[RunEvent]) -> list[RunEvent]:
    return [
        event
        for event in events
        if event.event_type == "ExtensionStateChanged" and event.payload.get("namespace") == ARCHIVE_NAMESPACE
    ]


def archive_before(services: Services, iteration: int) -> Mapping[str, JsonValue]:
    """The archive as it was when ``iteration`` started: the seed archive or an earlier iteration's update."""
    allowed = {archive_operation(services, None), *(archive_operation(services, number) for number in range(iteration))}
    recorded = [event for event in archive_events(services.store.events()) if event.operation_id in allowed]
    if not recorded:
        raise RuntimeError("ParetoSaddler has no archive yet; the seed archive must be recorded at start")
    return recorded[-1].payload


def latest_archive(store: LocalRunStore) -> Mapping[str, JsonValue]:
    recorded = archive_events(store.events())
    if not recorded:
        raise RuntimeError("ParetoSaddler has no archive")
    return recorded[-1].payload


def development_costs(
    services: Services, pricing: Pricing, repetitions: int
) -> list[tuple[Candidate, Evaluation, tuple]]:
    """Every development-evaluated candidate in creation order, with its latest development evaluation's runs."""
    state = services.state()
    events = services.store.events()
    latest: dict[str, tuple[str, Evaluation]] = {}
    for operation, evaluation in state.evaluations.items():
        if evaluation.purpose == "development":
            latest[evaluation.candidate_id] = (operation, evaluation)
    members = []
    for candidate_id, candidate in state.candidates.items():
        if candidate_id not in latest:
            continue
        operation, evaluation = latest[candidate_id]
        costs = observation_costs(events, operation, pricing)
        members.append((candidate, evaluation, objective_runs(evaluation, repetitions, costs)))
    return members


def update_archive(services: Services, operation: str, iteration: int, pricing: Pricing) -> None:
    """Recompute the nondominated front over every development-evaluated candidate; the newest member is current."""
    if services.store.find("ExtensionStateChanged", operation) is not None:
        return
    repetitions = services.scenario.evaluation_repetitions
    members = development_costs(services, pricing, repetitions)
    front = pareto_front(members)
    services.store.append(
        "ExtensionStateChanged",
        operation,
        {
            "namespace": ARCHIVE_NAMESPACE,
            "schema_version": PARETO_DECISION_SCHEMA_VERSION,
            "iteration": iteration,
            "repetitions": repetitions,
            "evaluation_ids": [evaluation.evaluation_id for _, evaluation, _ in members],
            "archive_candidate_ids": [candidate.candidate_id for candidate, _, _, _ in front],
            "current_candidate_id": front[-1][0].candidate_id,
        },
    )


def archive_members(store: LocalRunStore, pricing: Pricing) -> list[dict[str, JsonValue]]:
    """The latest archive's members with their development score and mean cost."""
    archive = latest_archive(store)
    repetitions = cast(int, archive["repetitions"])
    evaluation_ids = set(cast(list[str], archive["evaluation_ids"]))
    events = store.events()
    by_candidate: dict[str, tuple[str, Evaluation]] = {}
    for operation, evaluation in RunState.replay(events).evaluations.items():
        if evaluation.evaluation_id in evaluation_ids:
            by_candidate[evaluation.candidate_id] = (operation, evaluation)
    members: list[dict[str, JsonValue]] = []
    for candidate_id in cast(list[str], archive["archive_candidate_ids"]):
        operation, evaluation = by_candidate[candidate_id]
        runs = objective_runs(evaluation, repetitions, observation_costs(events, operation, pricing))
        score = evaluation.aggregate_score
        assert score is not None
        members.append(
            {
                "candidate_id": candidate_id,
                "development_aggregate": score,
                "development_cost": mean_cost(runs),
                "development_evaluation_id": evaluation.evaluation_id,
            }
        )
    return members


class SeedArchive:
    """Start: the seed's development evaluation is the first archive."""

    name = "seed_archive"

    def __init__(self, pricing: Pricing) -> None:
        self.pricing = pricing

    async def run(self, services: Services) -> None:
        update_archive(services, archive_operation(services, None), 0, self.pricing)


# --- working harness --------------------------------------------------------------------------------------------


class ArchiveCurrent:
    """Working harness: the archive's current member (its newest nondominated candidate). No session chooses it."""

    name = "archive_current"
    role = "working_harness"
    requires: frozenset[str] = frozenset()
    provides = frozenset({"selection", "base", "working"})

    async def run(self, iteration: Iteration, services: Services) -> None:
        current_id = str(archive_before(services, iteration.number)["current_candidate_id"])
        current = services.state().candidates[current_id]
        iteration.put(
            "selection",
            CompositionPlan(
                parents=(current_id,),
                selections={},
                overrides={},
                rationale="Continue from the recorded Pareto current candidate.",
            ),
        )
        iteration.put("base", current)
        iteration.put("working", current)


class ArchivePreparation:
    """Working harness: from the second iteration, a coding agent prepares the current candidate before it is
    measured, using the training batch and mechanisms of the other archive members (donors).

    The session edits a copy of the current candidate. If it changes nothing or fails, the current candidate is the
    working harness; if its change is rejected, the iteration ends.
    """

    name = "archive_preparation"
    role = "working_harness"
    requires = frozenset({"base", "batch"})
    provides = frozenset({"working", "preparation"})

    async def run(self, iteration: Iteration, services: Services) -> None:
        number = iteration.number
        base: Candidate = iteration.get("base")
        if number == 0:
            iteration.put("preparation", None)
            return
        operation = services.op("iteration", number, "preparation")
        recorded = services.store.find("ExtensionStateChanged", operation)
        if recorded is None:
            recorded = await self._prepare(iteration, services, base, operation)
        iteration.put("preparation", dict(recorded.payload))
        prepared_id = recorded.payload.get("prepared_candidate_id")
        if prepared_id is None:
            iteration.record_evaluated(base)
            iteration.exit_early(
                Outcome(
                    label="mutation_rejected",
                    accepted=False,
                    resulting_candidate=base,
                    details={
                        "batch_case_ids": [case.case_id for case in iteration.get("batch")],
                        "verification_failure": "Pareto preparation rejected; retain the recorded current.",
                    },
                )
            )
            return
        iteration.put("working", services.state().candidates[str(prepared_id)])

    async def _prepare(self, iteration: Iteration, services: Services, base: Candidate, operation: str) -> RunEvent:
        number = iteration.number
        candidate_operation = services.op("iteration", number, "prepared-candidate")
        finalized = services.store.find("CandidateFinalized", candidate_operation)
        if finalized is not None:
            return self._record(
                services,
                operation,
                number,
                base,
                candidate_from(finalized.payload.get("candidate")).candidate_id,
                "prepared",
                list(cast(list[str], finalized.payload.get("donor_candidate_ids"))),
                str(finalized.payload.get("preparation_rationale")),
            )
        archive = archive_before(services, number)
        donors = [
            candidate_id
            for candidate_id in cast(list[str], archive["archive_candidate_ids"])
            if candidate_id != base.candidate_id
        ]
        spec = services.scenario.prompt_pack.session(
            PREPARATION_KIND,
            {
                "iteration": number,
                "candidate_ids": [base.candidate_id],
                "fixed_current_candidate_id": base.candidate_id,
                "donor_candidate_ids": list(donors),
                "train_case_ids": [case.case_id for case in iteration.get("batch")],
            },
        )
        harness_space = services.scenario.harness_space
        mutation_session = harness_space.begin_mutation(
            base,
            MutationContext(
                iteration=number,
                patch_label=spec.mutation_label or "preparation",
                evidence=None,
                workspace_root=services.store.run_dir / "workspaces" / f"iteration-{number:04d}-preparation",
            ),
        )
        try:
            result = await services.sessions.ensure(
                logical_operation_id=operation,
                spec=spec,
                source_workspace=mutation_session.workspace,
                mutation_session=mutation_session,
                result_validator=lambda value: preparation_failure_reason(value, base.candidate_id, donors),
                reject_changed_failure=True,
                metrics_context={
                    "stage": "proposal.preparation",
                    "iteration": number,
                    "candidate_id": base.candidate_id,
                },
            )
        except ModifiedPreparationFailure as error:
            # A failed attempt that changed its workspace is abandoned: the iteration ends (research branch).
            return self._record(services, operation, number, base, None, "rejected", [], str(error))
        except SessionRetriesExhausted as error:
            return self._record(
                services, operation, number, base, base.candidate_id, "failed_unchanged", [], str(error)
            )
        output = cast(Mapping[str, JsonValue], result.structured_output)
        used_donors = list(cast(list[str], output["donor_candidate_ids"]))
        rationale = str(output["rationale"])
        status, prepared_id = "unchanged", base.candidate_id
        # Only the preparation's own change can be rejected (as a patch is in FailureDrivenPatch); errors of the
        # session runner or the event log fail the run.
        try:
            outcome = services.sessions.mutation_outcome(logical_operation_id=operation, result=result)
            if _mutation_requested(outcome):
                harness_space.apply_mutation(mutation_session, outcome)
                candidate = harness_space.finalize(mutation_session)
                prepared = services.state().candidates.get(candidate.candidate_id, candidate)
                prepared_id, status = prepared.candidate_id, "prepared"
        except (FileNotFoundError, TypeError, ValueError) as error:
            return self._record(
                services, operation, number, base, None, "rejected", used_donors, f"{type(error).__name__}: {error}"
            )
        if status == "prepared":
            services.store.append(
                "CandidateFinalized",
                candidate_operation,
                {
                    "iteration": number,
                    "kind": "preparation",
                    "candidate": record(prepared),
                    "base_candidate_id": base.candidate_id,
                    "donor_candidate_ids": used_donors,
                    "preparation_rationale": rationale,
                },
            )
        return self._record(services, operation, number, base, prepared_id, status, used_donors, rationale)

    @staticmethod
    def _record(
        services: Services,
        operation: str,
        number: int,
        base: Candidate,
        prepared_id: str | None,
        status: str,
        donors: list[str],
        rationale: str,
    ) -> RunEvent:
        return services.store.append(
            "ExtensionStateChanged",
            operation,
            {
                "namespace": PREPARATION_NAMESPACE,
                "schema_version": PREPARATION_SCHEMA_VERSION,
                "iteration": number,
                "base_candidate_id": base.candidate_id,
                "prepared_candidate_id": prepared_id,
                "status": status,
                "donor_candidate_ids": donors,
                "rationale": rationale,
            },
        )


def preparation_failure_reason(result: SessionResult, current_id: str, donors: Sequence[str]) -> str | None:
    """The preparation output names the current candidate as its only parent and lists the donors it used, each an
    eligible archive member (the research branch's output schema enumerated them)."""
    reason = selection_failure_reason(result, (current_id,))
    if reason is not None:
        return reason
    output = result.structured_output
    assert output is not None
    used = output.get("donor_candidate_ids")
    if not isinstance(used, list) or any(not isinstance(item, str) for item in used):
        return "Preparation donor_candidate_ids must be a list of strings"
    ineligible = sorted(set(used) - set(donors))
    if ineligible:
        return f"Preparation donor_candidate_ids are not eligible archive members: {ineligible}"
    if not isinstance(output.get("rationale"), str) or not output.get("rationale"):
        return "Preparation rationale must be a non-empty string"
    return None


# --- evidence ---------------------------------------------------------------------------------------------------


class PricedMinibatchRun(MinibatchRun):
    """Evidence: the batch run without early exit, which fails the run at once when an observation of the working
    harness has no positive task-agent cost.

    The screen needs every cost of the batch run. Without them the research branch paid for the diagnosis session
    and the child's batch run before it failed at the screen; here the run fails before them."""

    def __init__(self, pricing: Pricing) -> None:
        super().__init__(early_exit=False)
        self.pricing = pricing

    async def run(self, iteration: Iteration, services: Services) -> None:
        await super().run(iteration, services)
        operation = services.op("iteration", iteration.number, "train-before")
        objective_runs(
            iteration.get("before_evaluation"),
            services.scenario.evaluation_repetitions,
            observation_costs(services.store.events(), operation, self.pricing),
        )


# --- gate -------------------------------------------------------------------------------------------------------


class QualityCostScreen:
    """Gate: re-run the batch with the child and promote it to development evaluation if the Bayesian bootstrap
    screen supports a promising (more accurate or cheaper) and safe (bounded accuracy loss) change."""

    name = "quality_cost_screen"
    role = "gate"
    requires = frozenset({"working", "batch", "before_evaluation", "child"})
    provides = frozenset({"after_evaluation", "verdict"})

    def __init__(self, parameters: Mapping[str, JsonValue], pricing: Pricing) -> None:
        # Repetitions come from the scenario when the screen runs.
        self.parameters = dict(parameters)
        self.pricing = pricing

    async def run(self, iteration: Iteration, services: Services) -> None:
        number = iteration.number
        working: Candidate = iteration.get("working")
        child: Candidate = iteration.get("child")
        after_operation = services.op("iteration", number, "train-after")
        child_evaluation = await services.evaluations.ensure(
            logical_operation_id=after_operation,
            candidate=child,
            cases=iteration.get("batch"),
            purpose="train_after",
            iteration=number,
        )
        if child.candidate_id not in {candidate.candidate_id for candidate in iteration.evaluated}:
            iteration.record_evaluated(child)
        before: Evaluation = iteration.get("before_evaluation")
        acceptance_operation = services.op("iteration", number, "acceptance")
        acceptance_event = services.store.find("AcceptanceDecided", acceptance_operation)
        if acceptance_event is None:
            repetitions = services.scenario.evaluation_repetitions
            events = services.store.events()
            before_operation = services.op("iteration", number, "train-before")
            verdict = screen(
                before,
                child_evaluation,
                objective_runs(before, repetitions, observation_costs(events, before_operation, self.pricing)),
                objective_runs(child_evaluation, repetitions, observation_costs(events, after_operation, self.pricing)),
                ParetoScreenParameters(repetitions=repetitions, **self.parameters),
            )
            acceptance_event = services.store.append(
                "AcceptanceDecided",
                acceptance_operation,
                {
                    "iteration": number,
                    "parent_candidate_id": working.candidate_id,
                    "parent_ids": list(_parent_ids(iteration)),
                    "child_candidate_id": child.candidate_id,
                    "verdict": record(verdict),
                    "schema_version": PARETO_DECISION_SCHEMA_VERSION,
                    "candidate_id": child.candidate_id,
                    "parent_evaluation_id": before.evaluation_id,
                    "child_evaluation_id": child_evaluation.evaluation_id,
                },
            )
        iteration.put("after_evaluation", child_evaluation)
        iteration.put("verdict", _verdict(acceptance_event.payload.get("verdict")))


# --- development evaluation -------------------------------------------------------------------------------------


class DevelopmentOnPromotion:
    """Development evaluation: evaluate a promoted child on the development set (once per candidate), then update
    the archive. The iteration carries forward the archive's current member."""

    name = "development_on_promotion"
    role = "development"
    requires = frozenset({"child", "verdict"})
    provides = frozenset({"development_evaluation", "outcome"})

    def __init__(self, policy: FullOnAcceptDevelopment, pricing: Pricing) -> None:
        self.policy = policy
        self.pricing = pricing

    async def run(self, iteration: Iteration, services: Services) -> None:
        number = iteration.number
        child: Candidate = iteration.get("child")
        verdict: PatchVerdict = iteration.get("verdict")
        development_operation = services.op("iteration", number, "development-gate")
        development_event = services.store.find("DevelopmentGateDecided", development_operation)
        if development_event is None:
            decision = self.policy.decide(verdict)
            development_event = services.store.append(
                "DevelopmentGateDecided",
                development_operation,
                {
                    "iteration": number,
                    "candidate_id": child.candidate_id,
                    "evaluate": decision.evaluate,
                    "reason": decision.reason,
                },
            )
        decision = DevelopmentDecision(
            evaluate=development_event.payload.get("evaluate") is True,
            reason=str(development_event.payload.get("reason", "")),
        )
        evaluation = None
        if decision.evaluate:
            development_operation = services.op("iteration", number, "development")
            evaluation = _existing_development(services, child.candidate_id, development_operation)
            if evaluation is None:
                evaluation = await services.evaluations.ensure(
                    logical_operation_id=development_operation,
                    candidate=child,
                    cases=services.scenario.development_cases,
                    purpose="development",
                    iteration=number,
                )
        iteration.put("development_evaluation", evaluation)
        if evaluation is not None:
            update_archive(services, archive_operation(services, number), number, self.pricing)
        current = services.state().candidates[str(latest_archive(services.store)["current_candidate_id"])]
        iteration.finish(
            Outcome(
                label="accepted" if verdict.accepted else "declined",
                accepted=verdict.accepted,
                resulting_candidate=current,
                resulting_from_state=True,
            )
        )


def _existing_development(services: Services, candidate_id: str, operation: str) -> Evaluation | None:
    """A candidate is evaluated on the development set at most once: an earlier operation's evaluation is reused.
    This iteration's own evaluation goes through the evaluation runner, which completes its bookkeeping on resume."""
    for evaluation_operation, evaluation in services.state().evaluations.items():
        if (
            evaluation_operation != operation
            and evaluation.candidate_id == candidate_id
            and evaluation.purpose == "development"
        ):
            return evaluation
    return None


# --- state ------------------------------------------------------------------------------------------------------


class ArchiveRecord:
    """State: record the promoted child, the archive and its current member with every iteration."""

    name = "archive_record"
    requires: frozenset[str] = frozenset()
    deferred_handlers: Mapping[str, object] = {}

    async def update(self, iteration: Iteration, services: Services) -> None:
        archive = latest_archive(services.store)
        verdict: PatchVerdict | None = iteration.maybe("verdict")
        outcome = iteration.outcome
        promoted = outcome is not None and outcome.accepted and verdict is not None
        iteration.add_details(
            {
                "promoted_candidate_id": iteration.get("child").candidate_id if promoted else None,
                "archive_candidate_ids": list(cast(list[str], archive["archive_candidate_ids"])),
                "current_candidate_id": archive["current_candidate_id"],
            }
        )


def reflection_preparation(iteration: Iteration, services: Services) -> Mapping[str, JsonValue]:
    """The preparation record, scheduled with the iteration's reflection from the second iteration on."""
    preparation = iteration.maybe("preparation")
    return {"preparation": preparation} if preparation is not None else {}


def reflection_session_preparation(obligation: Mapping[str, object], services: Services) -> Mapping[str, JsonValue]:
    """The scheduled preparation record, passed to the reflection session."""
    return {"preparation": cast(JsonValue, obligation["preparation"])} if "preparation" in obligation else {}


# --- final selection --------------------------------------------------------------------------------------------


class ArchiveSelection:
    """Final selection from the archive: its current member (``pareto``), the best development score (``score``)
    or the lowest development cost (``cost``); ties go to the newest member. The result also records the archive."""

    def __init__(self, preference: str, pricing: Pricing) -> None:
        if preference not in FINAL_SELECTIONS:
            raise ValueError(f"ParetoSaddler final_selection must be one of {list(FINAL_SELECTIONS)}")
        self.preference = preference
        self.pricing = pricing
        self.name = f"archive_{preference}"

    def select(self, services: Services) -> FinalChoice:
        members = archive_members(services.store, self.pricing)
        archive = latest_archive(services.store)
        if self.preference == "pareto":
            selected = next(member for member in members if member["candidate_id"] == archive["current_candidate_id"])
        elif self.preference == "cost":
            selected = min(reversed(members), key=lambda member: cast(float, member["development_cost"]))
        else:
            selected = max(reversed(members), key=lambda member: cast(float, member["development_aggregate"]))
        state = services.state()
        evaluation = next(
            evaluation
            for evaluation in state.evaluations.values()
            if evaluation.evaluation_id == selected["development_evaluation_id"]
        )
        return FinalChoice(
            candidate=state.candidates[str(selected["candidate_id"])],
            evaluation=evaluation,
            score=cast(float, selected["development_aggregate"]),
            result_details={
                "current_candidate_id": archive["current_candidate_id"],
                "archive": cast(JsonValue, members),
                "archive_candidate_ids": [member["candidate_id"] for member in members],
            },
        )
