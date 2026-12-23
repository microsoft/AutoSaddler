"""Shared optimization components: they make up AutoSaddler, and other methods reuse them.

Each class fills one role. Together they reproduce the V2 engine's iteration, with the same operation IDs and
event payloads, so V2 runs can be compared with V3 runs event by event.

Slots exchanged through the iteration (see ``Iteration``):

* ``batch``: the training cases (tuple of ``Case``)
* ``selection``: the parent-selection plan (``CompositionPlan``)
* ``base``: the accepted version the iteration keeps if nothing is accepted (with ``AgentParentSelection`` also the
  version it starts from)
* ``working``: the harness that is evaluated and patched (``base``, a composition of accepted versions, or the
  harness ``LatestNodePreparation`` prepared)
* ``before_evaluation`` / ``evidence``: the working harness's training evaluation and the evidence built from it
* ``child`` / ``diagnosis`` / ``mutation_label``: the patched harness, the diagnosis session, its patch label
* ``after_evaluation`` / ``verdict``: the child's training evaluation and the acceptance verdict
* ``development_evaluation``: the child's development evaluation, or ``None``

Some components take hooks, so a method can add its own context without replacing the component:
``extra_context`` adds keys to a session's context, and ``Reflection`` can also add keys to the reflection it schedules
and act on the lessons before the reflection completes. Opt-in flags change a component's behaviour for methods
that need it: ``MinibatchRun(early_exit=False)`` and ``FailureDrivenPatch(keep_recorded_candidate=True)``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import cast

from autosaddler.v3.core.domain import Candidate, Case, Evaluation, JsonValue, PatchVerdict, canonical_json, sha256_digest
from autosaddler.v3.core.events import RunEvent
from autosaddler.v3.core.policies import (
    DevelopmentDecision,
    EpochShuffledTaskSelectionPolicy,
    FixedTaskSelectionPolicy,
    FullOnAcceptDevelopment,
    MatchedValidStrictImprovement,
    MeanDevelopmentRanking,
    V1EpochShuffledTaskSelectionPolicy,
)
from autosaddler.v3.core.ports import CompositionPlan, MutationContext, MutationOutcome
from autosaddler.v3.core.run_state import RunState
from autosaddler.v3.core.serde import candidate_from, record
from autosaddler.v3.foundation.sessions import SessionRetriesExhausted
from autosaddler.v3.orchestrator.context import Iteration, Outcome, Services
from autosaddler.v3.orchestrator.recipe import FinalChoice
from autosaddler.v3.prompting.models import SessionResult

# Adds keys to a session context from the iteration's values.
ContextHook = Callable[[Iteration, Services], Mapping[str, JsonValue]]
# Adds keys to the context of a deferred session from its obligation.
ObligationContextHook = Callable[[Mapping[str, object], Services], Mapping[str, JsonValue]]
# Acts on a reflection's lessons before the reflection is recorded as complete. A run stopped after the hook and
# before the reflection completes runs the hook again when it resumes, so the hook must be idempotent: it records
# its effects as store events with stable operation IDs and the same payloads (``LocalRunStore.append`` keeps the
# first), and has no other side effects.
LessonsHook = Callable[[str, Mapping[str, object], Sequence[JsonValue], Services], None]
# Acts on a reflection abandoned after its session retries, before the abandonment is recorded; idempotent for the
# same reason as ``LessonsHook``.
AbandonedHook = Callable[[str, Mapping[str, object], Services], None]


def _extended(context: dict[str, JsonValue], extra: Mapping[str, JsonValue], label: str) -> dict[str, JsonValue]:
    """``context`` plus ``extra``; a hook may add keys but not replace the component's own."""
    conflicts = sorted(extra.keys() & context.keys())
    if conflicts:
        raise ValueError(f"{label} hook overrides context keys: {conflicts}")
    return {**context, **extra}


# --- start ------------------------------------------------------------------------------------------------------


class SelectionSessionCheck:
    """Builds the ``select`` session once at start, so a prompt pack without it fails before any paid work."""

    name = "selection_session_check"

    async def run(self, services: Services) -> None:
        services.scenario.prompt_pack.session("select", _preparation_context(services, 0, [], {}))


class SeedDevelopmentEvaluation:
    """Evaluates the seed harness on the development set once, when the run starts."""

    name = "seed_development_evaluation"

    async def run(self, services: Services) -> None:
        state = services.state()
        seed = state.candidates[state.accepted_candidate_ids[0]]
        await services.evaluations.ensure(
            logical_operation_id=services.op("seed", "development"),
            candidate=seed,
            cases=services.scenario.development_cases,
            purpose="development",
            iteration=0,
        )


# --- training tasks ---------------------------------------------------------------------------------------------


class PolicyBatch:
    """Training tasks: a fixed or epoch-shuffled mini-batch from the training set."""

    role = "training_tasks"
    requires: frozenset[str] = frozenset()
    provides = frozenset({"batch"})

    def __init__(
        self,
        policy: FixedTaskSelectionPolicy | EpochShuffledTaskSelectionPolicy | V1EpochShuffledTaskSelectionPolicy,
    ) -> None:
        self.policy = policy
        if isinstance(policy, FixedTaskSelectionPolicy):
            self.name = "fixed_batch"
        elif isinstance(policy, V1EpochShuffledTaskSelectionPolicy):
            self.name = "v1_epoch_shuffled_batch"
        else:
            self.name = "epoch_shuffled_batch"

    async def run(self, iteration: Iteration, services: Services) -> None:
        batch_operation = services.op("iteration", iteration.number, "batch")
        batch_event = services.store.find("BatchSampled", batch_operation)
        if batch_event is None:
            selection = self.policy.select(services.scenario.train_cases, iteration.number)
            batch_event = services.store.append(
                "BatchSampled",
                batch_operation,
                {
                    "iteration": iteration.number,
                    "case_ids": list(selection.case_ids),
                    "provenance": selection.provenance,
                },
            )
        case_ids = _string_list(batch_event.payload.get("case_ids"), "sampled case_ids")
        cases_by_id = {case.case_id: case for case in services.scenario.train_cases}
        iteration.put("batch", tuple(cases_by_id[case_id] for case_id in case_ids))


# --- working harness --------------------------------------------------------------------------------------------


class AgentParentSelection:
    """Working harness: a coding agent selects an accepted version, or composes several.

    The harness is chosen before the training batch, so the session does not see the batch. The V2 regression
    tests reorder the recipe so that the batch comes first; only then are its case IDs passed to the session.
    """

    name = "agent_parent_selection"
    role = "working_harness"
    requires: frozenset[str] = frozenset()
    provides = frozenset({"selection", "base", "working"})

    def __init__(self, extra_context: ContextHook | None = None) -> None:
        self.extra_context = extra_context

    async def run(self, iteration: Iteration, services: Services) -> None:
        state = services.state()
        component_source_options: dict[str, list[str]] = {}
        for candidate_id in state.accepted_candidate_ids:
            change = state.candidates[candidate_id].change
            if change is None:
                continue
            for unit in change.changed_units:
                component_source_options.setdefault(unit, []).append(candidate_id)
        context: dict[str, JsonValue] = {
            "iteration": iteration.number,
            "candidate_ids": list(state.accepted_candidate_ids),
            "component_source_options": component_source_options,
        }
        if iteration.has("batch"):
            context["train_case_ids"] = [case.case_id for case in iteration.get("batch")]
        if self.extra_context is not None:
            context = _extended(context, self.extra_context(iteration, services), "Parent selection")
        evolve = await services.sessions.ensure(
            logical_operation_id=services.op("iteration", iteration.number, "evolve"),
            spec=services.scenario.prompt_pack.session("evolve", context),
            source_workspace=None,
            result_validator=lambda result: selection_failure_reason(result, state.accepted_candidate_ids),
            metrics_context={"stage": "proposal.selection", "iteration": iteration.number},
        )
        plan = selection_plan(evolve, state.accepted_candidate_ids)
        base = state.candidates[plan.parents[0]]
        working = base
        if plan.selections:
            composition_operation = services.op("iteration", iteration.number, "composition")
            composition_event = services.store.find("CandidateFinalized", composition_operation)
            if composition_event is None:
                composed = services.scenario.harness_space.compose(plan)
                working = state.candidates.get(composed.candidate_id, composed)
                services.store.append(
                    "CandidateFinalized",
                    composition_operation,
                    {"iteration": iteration.number, "kind": "composition", "candidate": record(working)},
                )
            else:
                working = candidate_from(composition_event.payload.get("candidate"))
        iteration.put("selection", plan)
        iteration.put("base", base)
        iteration.put("working", working)


class LatestNodePreparation:
    """Working harness, as in V1 AutoSaddler: a coding agent prepares the harness to patch (V1's Session 0).

    The iteration starts from the latest candidate that reached the training gate, accepted or declined (the seed
    before any), as V1 started from its latest non-abandoned DAG node; iterations that ended before the gate (every
    task passed, or the mutation was rejected) leave no such candidate. After the first iteration (V1 skipped
    Session 0 in its first iteration), a selection session sees the training batch, the optimization history, and a
    read-only copy of every such candidate's harness, and edits the workspace freely: continue from the latest
    candidate, revert regressions, switch to another candidate's harness, or port changes from several. If the
    session fails, changes nothing, or its change is rejected, the latest candidate is the working harness.

    The accepted pool is unchanged by this choice: ``base`` is the latest accepted candidate, which the iteration
    keeps unless its child is accepted.
    """

    name = "latest_node_preparation"
    role = "working_harness"
    requires = frozenset({"batch"})
    provides = frozenset({"selection", "base", "working"})

    async def run(self, iteration: Iteration, services: Services) -> None:
        number = iteration.number
        state = services.state()
        node_ids = gated_candidate_ids(services.store.events(), state)
        latest = state.candidates[node_ids[-1]]
        base = state.candidates[state.accepted_candidate_ids[-1]]
        case_ids = list(_case_ids(iteration.get("batch")))
        if number == 0:
            plan = CompositionPlan(
                parents=(latest.candidate_id,),
                selections={},
                overrides={},
                rationale="First iteration: the latest candidate is the working harness without a selection session.",
            )
            iteration.put("selection", plan)
            iteration.put("base", base)
            iteration.put("working", latest)
            return
        preparation_operation = services.op("iteration", number, "selection")
        prepared = services.store.find("HarnessPrepared", preparation_operation)
        if prepared is None:
            prepared = await self._prepare(iteration, services, latest, node_ids, case_ids, preparation_operation)
        state = services.state()
        working = state.candidates[str(prepared.payload.get("working_candidate_id"))]
        plan = CompositionPlan(
            parents=_string_list(prepared.payload.get("selection_parent_ids"), "prepared selection parent IDs"),
            selections={},
            overrides={},
            rationale=str(prepared.payload.get("rationale") or "Continued from the latest candidate."),
        )
        iteration.put("selection", plan)
        iteration.put("base", base)
        iteration.put("working", working)

    async def _prepare(
        self,
        iteration: Iteration,
        services: Services,
        latest: Candidate,
        node_ids: tuple[str, ...],
        case_ids: list[str],
        preparation_operation: str,
    ):
        number = iteration.number
        harness_space = services.scenario.harness_space
        session_operation = services.op("iteration", number, "select")
        mutation_session = harness_space.begin_mutation(
            latest,
            MutationContext(
                iteration=number,
                patch_label="selection",
                evidence=None,
                workspace_root=services.store.run_dir / "workspaces" / f"iteration-{number:04d}-selection",
            ),
        )
        state = services.state()
        materialized = [harness_space.materialize(state.candidates[candidate_id], "inspect") for candidate_id in node_ids]
        try:
            spec = services.scenario.prompt_pack.session(
                "select",
                _preparation_context(
                    services,
                    number,
                    case_ids,
                    {harness.candidate_id: str(harness.root) for harness in materialized},
                ),
            )
            try:
                result = await services.sessions.ensure(
                    logical_operation_id=session_operation,
                    spec=spec,
                    source_workspace=mutation_session.workspace,
                    mutation_session=mutation_session,
                    result_validator=lambda value: preparation_failure_reason(value, node_ids),
                    metrics_context={
                        "stage": "proposal.selection",
                        "iteration": number,
                        "candidate_id": latest.candidate_id,
                    },
                )
            except SessionRetriesExhausted as error:
                return self._record(
                    services, preparation_operation, number, latest, latest, (), "", "session_failed", str(error)
                )
        finally:
            for harness in materialized:
                harness.release()

        referenced, rationale = preparation_record(result, node_ids)
        outcome = services.sessions.mutation_outcome(logical_operation_id=session_operation, result=result)
        if not _mutation_requested(outcome):
            return self._record(services, preparation_operation, number, latest, latest, referenced, rationale,
                                "unchanged", None)
        try:
            harness_space.apply_mutation(mutation_session, outcome)
            candidate = harness_space.finalize(mutation_session)
        except (FileNotFoundError, TypeError, ValueError, RuntimeError) as error:
            # V1 restored the provisional base when the prepared harness failed verification.
            return self._record(services, preparation_operation, number, latest, latest, referenced, rationale,
                                "rejected", f"{type(error).__name__}: {error}")
        working = services.state().candidates.get(candidate.candidate_id, candidate)
        return self._record(services, preparation_operation, number, latest, working, referenced, rationale,
                            "prepared", None)

    @staticmethod
    def _record(
        services: Services,
        preparation_operation: str,
        number: int,
        latest: Candidate,
        working: Candidate,
        referenced: tuple[str, ...],
        rationale: str,
        status: str,
        failure: str | None,
    ):
        if working.candidate_id not in services.state().candidates:
            services.store.append(
                "CandidateFinalized",
                services.op("iteration", number, "prepared-candidate"),
                {"iteration": number, "kind": "selection", "candidate": record(working)},
            )
        parents = (latest.candidate_id, *(item for item in referenced if item != latest.candidate_id))
        return services.store.append(
            "HarnessPrepared",
            preparation_operation,
            {
                "iteration": number,
                "status": status,
                "latest_candidate_id": latest.candidate_id,
                "working_candidate_id": working.candidate_id,
                "selection_parent_ids": list(parents),
                "rationale": rationale,
                "failure": failure,
            },
        )


def _mutation_requested(outcome: MutationOutcome) -> bool:
    """Whether the session changed the harness: a non-empty workspace delta, or structured ``updates`` for harness
    spaces that do not capture workspace deltas."""
    if outcome.workspace_delta is not None:
        return bool(outcome.workspace_delta.changed_paths)
    output = outcome.result.structured_output
    updates = output.get("updates") if isinstance(output, Mapping) else None
    return isinstance(updates, Mapping) and bool(updates)


def gated_candidate_ids(events: Sequence[RunEvent], state: RunState) -> tuple[str, ...]:
    """The seed, then every candidate that reached the training gate, in iteration order."""
    nodes = [state.accepted_candidate_ids[0]]
    for event in events:
        if event.event_type != "AcceptanceDecided":
            continue
        candidate_id = event.payload.get("child_candidate_id")
        if isinstance(candidate_id, str) and candidate_id in state.candidates:
            if candidate_id in nodes:
                nodes.remove(candidate_id)
            nodes.append(candidate_id)
    return tuple(nodes)


def _preparation_context(
    services: Services,
    number: int,
    case_ids: list[str],
    harness_roots: Mapping[str, str],
) -> dict[str, JsonValue]:
    events = services.store.events()
    state = services.state()
    node_ids = gated_candidate_ids(events, state)
    verdicts: dict[str, Mapping[str, JsonValue]] = {}
    iterations: dict[str, int] = {}
    for event in events:
        if event.event_type == "AcceptanceDecided":
            candidate_id = str(event.payload.get("child_candidate_id"))
            verdict = event.payload.get("verdict")
            if isinstance(verdict, Mapping):
                verdicts[candidate_id] = verdict
            iteration_number = event.payload.get("iteration")
            if isinstance(iteration_number, int):
                iterations[candidate_id] = iteration_number
    accepted = set(state.accepted_candidate_ids)
    candidates: list[JsonValue] = []
    for candidate_id in node_ids:
        candidate = state.candidates[candidate_id]
        verdict = verdicts.get(candidate_id, {})
        candidates.append(
            {
                "candidate_id": candidate_id,
                "iteration": iterations.get(candidate_id),
                "status": "seed" if candidate_id == node_ids[0] else ("accepted" if candidate_id in accepted else "declined"),
                "parent_ids": list(candidate.parent_ids),
                "development_aggregate": _latest_development_aggregate(services, candidate_id),
                "train_before_score": verdict.get("before_score"),
                "train_after_score": verdict.get("after_score"),
                "changed_units": list(candidate.change.changed_units) if candidate.change is not None else [],
                "harness_root": harness_roots.get(candidate_id),
            }
        )
    return {
        "iteration": number,
        "selection_mode": "latest_node",
        "candidate_ids": list(node_ids),
        "latest_candidate_id": node_ids[-1],
        "train_case_ids": list(case_ids),
        "candidates": candidates,
    }


def preparation_record(result: SessionResult, allowed: Sequence[str]) -> tuple[tuple[str, ...], str]:
    output = result.structured_output
    if not isinstance(output, Mapping):
        raise TypeError("Selection session produced no structured output")
    referenced = _string_list(output.get("parent_candidate_ids"), "selection parent_candidate_ids")
    unknown = sorted(set(referenced) - set(allowed))
    if unknown or len(set(referenced)) != len(referenced):
        raise ValueError(f"Selection session must reference unique known candidates: unknown={unknown}")
    reasoning = output.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning:
        raise TypeError("Selection reasoning must be a non-empty string")
    return referenced, reasoning


def preparation_failure_reason(result: SessionResult, allowed: Sequence[str]) -> str | None:
    try:
        preparation_record(result, allowed)
    except (TypeError, ValueError) as error:
        return str(error)
    return None


# --- evidence ---------------------------------------------------------------------------------------------------


class MinibatchRun:
    """Evidence: run the working harness on the batch; end the iteration early if every task succeeds.

    With ``early_exit=False`` the iteration continues even when every task succeeds, for methods that also look
    for improvements other than fixing failures (for example lower cost).
    """

    role = "evidence"
    requires = frozenset({"working", "base", "batch"})
    provides = frozenset({"before_evaluation", "evidence"})

    def __init__(self, *, early_exit: bool = True) -> None:
        self.early_exit = early_exit
        self.name = "minibatch_run" if early_exit else "minibatch_run_without_early_exit"

    async def run(self, iteration: Iteration, services: Services) -> None:
        working: Candidate = iteration.get("working")
        evaluation = await services.evaluations.ensure(
            logical_operation_id=services.op("iteration", iteration.number, "train-before"),
            candidate=working,
            cases=iteration.get("batch"),
            purpose="train_before",
            iteration=iteration.number,
        )
        iteration.record_evaluated(working)
        iteration.put("before_evaluation", evaluation)
        if self.early_exit and all(observation.disposition == "success" for observation in evaluation.observations):
            iteration.exit_early(
                Outcome(
                    label="no_training_failures",
                    accepted=False,
                    resulting_candidate=iteration.get("base"),
                    details=_selection_details(iteration),
                )
            )
            return
        iteration.put("evidence", services.scenario.evidence_builder.build(evaluation))


# --- harness update ---------------------------------------------------------------------------------------------


class FailureDrivenPatch:
    """Harness update: a coding agent diagnoses the failures and patches the working harness."""

    name = "failure_driven_patch"
    role = "harness_update"
    requires = frozenset({"working", "base", "batch", "evidence"})
    provides = frozenset({"child", "diagnosis", "mutation_label"})

    def __init__(
        self,
        session_context: Mapping[str, JsonValue] | None = None,
        extra_context: ContextHook | None = None,
        *,
        keep_recorded_candidate: bool = False,
    ) -> None:
        # Extra prompt context, for example the selection mode the prompt pack describes.
        self.session_context = dict(session_context or {})
        self.extra_context = extra_context
        # A child whose content equals a recorded candidate keeps that candidate's record (its lineage and its place
        # in creation order), for methods that order candidates by age.
        self.keep_recorded_candidate = keep_recorded_candidate

    async def run(self, iteration: Iteration, services: Services) -> None:
        number = iteration.number
        working: Candidate = iteration.get("working")
        case_ids = _case_ids(iteration.get("batch"))
        evidence = iteration.get("evidence")
        candidate_operation = services.op("iteration", number, "candidate")
        diagnosis_operation = services.op("iteration", number, "diagnose-patch")
        # A rejection is final. On resume, end the iteration as recorded instead of asking the session again,
        # whose retry budget may now fail with a different reason.
        rejected = services.store.find("MutationRejected", candidate_operation)
        if rejected is not None:
            self._exit_rejected(
                iteration, case_ids, str(rejected.payload.get("verification_failure", "mutation rejected"))
            )
            return
        context: dict[str, JsonValue] = {
            "iteration": number,
            "candidate_ids": [working.candidate_id],
            "train_case_ids": list(case_ids),
            "evidence": record(evidence),
            **self.session_context,
        }
        if self.extra_context is not None:
            context = _extended(context, self.extra_context(iteration, services), "Diagnosis")
        spec = services.scenario.prompt_pack.session("diagnose_patch", context)
        mutation_context = MutationContext(
            iteration=number,
            patch_label=spec.mutation_label or "diagnosis-patch",
            evidence=evidence,
            workspace_root=services.store.run_dir / "workspaces" / f"iteration-{number:04d}-mutation",
        )
        mutation_session = services.scenario.harness_space.begin_mutation(working, mutation_context)
        try:
            diagnosis = await services.sessions.ensure(
                logical_operation_id=diagnosis_operation,
                spec=spec,
                source_workspace=mutation_session.workspace,
                mutation_session=mutation_session,
                metrics_context={
                    "stage": "proposal.patch",
                    "iteration": number,
                    "candidate_id": working.candidate_id,
                },
            )
        except SessionRetriesExhausted as error:
            self._reject(iteration, services, candidate_operation, diagnosis_operation, case_ids,
                         f"diagnosis session failed after retries: {error}")
            return

        finalized = services.store.find("CandidateFinalized", candidate_operation)
        if finalized is None:
            try:
                outcome = services.sessions.mutation_outcome(logical_operation_id=diagnosis_operation, result=diagnosis)
                services.scenario.harness_space.apply_mutation(mutation_session, outcome)
                child = services.scenario.harness_space.finalize(mutation_session)
                if self.keep_recorded_candidate:
                    child = services.state().candidates.get(child.candidate_id, child)
                # The built-in harness spaces refuse an empty change; a candidate is identified by its content, so a
                # harness space that does not would make the child the working harness itself.
                if child.candidate_id == working.candidate_id:
                    raise ValueError("The patch reproduces the working harness")
            except (FileNotFoundError, TypeError, ValueError) as error:
                self._reject(iteration, services, candidate_operation, diagnosis_operation, case_ids,
                             f"{type(error).__name__}: {error}")
                return
            services.store.append(
                "CandidateFinalized",
                candidate_operation,
                {"iteration": number, "candidate": record(child)},
            )
        else:
            child = candidate_from(finalized.payload.get("candidate"))
        iteration.put("child", child)
        iteration.put("diagnosis", diagnosis)
        iteration.put("mutation_label", mutation_context.patch_label)

    def _reject(
        self,
        iteration: Iteration,
        services: Services,
        candidate_operation: str,
        diagnosis_operation: str,
        case_ids: tuple[str, ...],
        reason: str,
    ) -> None:
        services.store.append(
            "MutationRejected",
            candidate_operation,
            {
                "iteration": iteration.number,
                "parent_ids": list(_parent_ids(iteration)),
                "batch_case_ids": list(case_ids),
                "diagnosis_operation_id": diagnosis_operation,
                "verification_failure": reason,
            },
        )
        self._exit_rejected(iteration, case_ids, reason)

    @staticmethod
    def _exit_rejected(iteration: Iteration, case_ids: tuple[str, ...], reason: str) -> None:
        iteration.exit_early(
            Outcome(
                label="mutation_rejected",
                accepted=False,
                resulting_candidate=iteration.get("base"),
                details={"batch_case_ids": list(case_ids), "verification_failure": reason},
            )
        )


# --- gate -------------------------------------------------------------------------------------------------------


class StrictImprovementGate:
    """Gate: re-run the batch with the child and keep it only if it is strictly better."""

    name = "strict_improvement_gate"
    role = "gate"
    requires = frozenset({"working", "base", "batch", "before_evaluation", "child"})
    provides = frozenset({"after_evaluation", "verdict", "outcome"})

    def __init__(self, acceptance: MatchedValidStrictImprovement) -> None:
        self.acceptance = acceptance

    async def run(self, iteration: Iteration, services: Services) -> None:
        number = iteration.number
        working: Candidate = iteration.get("working")
        child: Candidate = iteration.get("child")
        child_evaluation = await services.evaluations.ensure(
            logical_operation_id=services.op("iteration", number, "train-after"),
            candidate=child,
            cases=iteration.get("batch"),
            purpose="train_after",
            iteration=number,
        )
        iteration.record_evaluated(child)
        acceptance_operation = services.op("iteration", number, "acceptance")
        acceptance_event = services.store.find("AcceptanceDecided", acceptance_operation)
        if acceptance_event is None:
            verdict = self.acceptance.compare(iteration.get("before_evaluation"), child_evaluation)
            acceptance_event = services.store.append(
                "AcceptanceDecided",
                acceptance_operation,
                {
                    "iteration": number,
                    "parent_candidate_id": working.candidate_id,
                    "parent_ids": list(_parent_ids(iteration)),
                    "child_candidate_id": child.candidate_id,
                    "verdict": record(verdict),
                },
            )
        verdict = _verdict(acceptance_event.payload.get("verdict"))
        iteration.put("after_evaluation", child_evaluation)
        iteration.put("verdict", verdict)
        iteration.finish(
            Outcome(
                label="accepted" if verdict.accepted else "declined",
                accepted=verdict.accepted,
                resulting_candidate=child if verdict.accepted else iteration.get("base"),
            )
        )


# --- development evaluation -------------------------------------------------------------------------------------


class DevelopmentOnAccept:
    """Development evaluation: evaluate the child on the full development set if the gate kept it."""

    name = "development_on_accept"
    role = "development"
    requires = frozenset({"child", "verdict"})
    provides = frozenset({"development_evaluation"})

    def __init__(self, policy: FullOnAcceptDevelopment) -> None:
        self.policy = policy

    async def run(self, iteration: Iteration, services: Services) -> None:
        number = iteration.number
        child: Candidate = iteration.get("child")
        development_operation = services.op("iteration", number, "development-gate")
        development_event = services.store.find("DevelopmentGateDecided", development_operation)
        if development_event is None:
            decision = self.policy.decide(iteration.get("verdict"))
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
            evaluate=_required_bool(development_event.payload.get("evaluate"), "Development gate evaluate"),
            reason=str(development_event.payload.get("reason", "")),
        )
        evaluation = None
        if decision.evaluate:
            evaluation = await services.evaluations.ensure(
                logical_operation_id=services.op("iteration", number, "development"),
                candidate=child,
                cases=services.scenario.development_cases,
                purpose="development",
                iteration=number,
            )
        iteration.put("development_evaluation", evaluation)


# --- state ------------------------------------------------------------------------------------------------------


class AcceptedPool:
    """State: record each evaluated child, adding it to the accepted pool if the gate kept it."""

    name = "accepted_pool"
    requires = frozenset({"child", "verdict", "before_evaluation", "after_evaluation", "development_evaluation"})
    deferred_handlers: Mapping[str, object] = {}

    async def update(self, iteration: Iteration, services: Services) -> None:
        if not iteration.has("verdict"):
            return
        child: Candidate = iteration.get("child")
        verdict: PatchVerdict = iteration.get("verdict")
        development: Evaluation | None = iteration.get("development_evaluation")
        services.store.append(
            "EvolutionRecorded",
            services.op("iteration", iteration.number, "evolution"),
            {
                "iteration": iteration.number,
                "candidate_id": child.candidate_id,
                "parent_ids": list(child.parent_ids),
                "accepted": verdict.accepted,
                "train_before_evaluation_id": iteration.get("before_evaluation").evaluation_id,
                "train_after_evaluation_id": iteration.get("after_evaluation").evaluation_id,
                "development_aggregate": development.aggregate_score if development else None,
            },
        )


class Reflection:
    """State: schedule a reflection on every evaluated child; it runs before the next iteration.

    The reflection session writes lessons that later selection, diagnosis and reflection sessions read. An
    ``after_lessons`` hook may run more than once for a reflection (see ``LessonsHook``). A reflection whose session
    retries are exhausted is abandoned without lessons; an ``after_abandoned`` hook runs first (see ``AbandonedHook``).
    """

    name = "reflection"
    requires = frozenset(
        {
            "selection",
            "base",
            "working",
            "batch",
            "before_evaluation",
            "child",
            "diagnosis",
            "mutation_label",
            "after_evaluation",
            "verdict",
            "development_evaluation",
        }
    )

    def __init__(
        self,
        session_context: Mapping[str, JsonValue] | None = None,
        *,
        obligation_context: ContextHook | None = None,
        extra_context: ObligationContextHook | None = None,
        after_lessons: LessonsHook | None = None,
        after_abandoned: AbandonedHook | None = None,
    ) -> None:
        self.deferred_handlers = {"reflect": self._reflect}
        self.session_context = dict(session_context or {})
        # obligation_context adds keys to the scheduled reflection; extra_context to the reflection session's context.
        self.obligation_context = obligation_context
        self.extra_context = extra_context
        self.after_lessons = after_lessons
        self.after_abandoned = after_abandoned

    async def update(self, iteration: Iteration, services: Services) -> None:
        if not iteration.has("verdict"):
            return
        number = iteration.number
        child: Candidate = iteration.get("child")
        working: Candidate = iteration.get("working")
        plan: CompositionPlan = iteration.get("selection")
        # The harness the iteration started from: the selected parent (AgentParentSelection's base) or the latest
        # candidate (LatestNodePreparation).
        base: Candidate = services.state().candidates[plan.parents[0]]
        verdict: PatchVerdict = iteration.get("verdict")
        before: Evaluation = iteration.get("before_evaluation")
        after: Evaluation = iteration.get("after_evaluation")
        development: Evaluation | None = iteration.get("development_evaluation")
        diagnosis: SessionResult = iteration.get("diagnosis")
        obligation_id = sha256_digest(
            canonical_json({"iteration": number, "candidate_id": child.candidate_id, "kind": "reflect"})
        )
        obligation: dict[str, JsonValue] = {
            "obligation_id": obligation_id,
            "owning_iteration": number,
            "candidate_id": child.candidate_id,
            "parent_candidate_id": base.candidate_id,
            "working_parent_candidate_id": working.candidate_id,
            "selection_parent_ids": list(plan.parents),
            "component_sources": dict(plan.selections),
            "selection_rationale": plan.rationale,
            "session_kind": "reflect",
            "train_case_ids": list(_case_ids(iteration.get("batch"))),
            "train_before_aggregate": before.aggregate_score,
            "train_after_aggregate": after.aggregate_score,
            "train_before_case_scores": _case_aggregate_scores(before),
            "train_after_case_scores": _case_aggregate_scores(after),
            "accepted_by_minibatch_gate": verdict.accepted,
            "parent_development_aggregate": _latest_development_aggregate(services, base.candidate_id),
            "candidate_development_aggregate": development.aggregate_score if development else None,
            "changed_components": list(child.change.changed_units) if child.change is not None else [],
            "updates": dict(_optional_session_mapping(diagnosis, "updates")),
            "diagnosis": _optional_session_string(diagnosis, "diagnosis"),
            "patch_phase": iteration.get("mutation_label"),
            "acceptance_reason": verdict.reason,
        }
        if self.obligation_context is not None:
            obligation = _extended(obligation, self.obligation_context(iteration, services), "Reflection obligation")
        services.store.append("DeferredWorkScheduled", services.op("iteration", number, "deferred-reflect"), obligation)

    async def _reflect(self, obligation_id: str, obligation: Mapping[str, object], services: Services) -> None:
        candidate_id = str(obligation.get("candidate_id", ""))
        train_case_ids = _string_list(obligation.get("train_case_ids"), "deferred train case IDs")
        owning_iteration = cast(int, obligation.get("owning_iteration"))
        context: dict[str, JsonValue] = {
            "iteration": owning_iteration,
            "candidate_ids": [candidate_id],
            "train_case_ids": list(train_case_ids),
            **self.session_context,
        }
        for key in _REFLECTION_CONTEXT_KEYS:
            context[key] = cast(JsonValue, obligation.get(key))
        if self.extra_context is not None:
            context = _extended(context, self.extra_context(obligation, services), "Reflection")
        try:
            result = await services.sessions.ensure(
                logical_operation_id=services.op("deferred", obligation_id, "reflect"),
                spec=services.scenario.prompt_pack.session("reflect", context),
                source_workspace=None,
                result_validator=lambda value: reflection_failure_reason(value, train_case_ids),
                metrics_context={
                    "stage": "proposal.reflection",
                    "iteration": owning_iteration,
                    "candidate_id": candidate_id,
                },
            )
        except SessionRetriesExhausted as error:
            if self.after_abandoned is not None:
                self.after_abandoned(obligation_id, obligation, services)
            services.store.append(
                "DeferredWorkAbandoned",
                services.op("deferred", obligation_id, "abandon"),
                {"obligation_id": obligation_id, "candidate_id": candidate_id, "reason": str(error)},
            )
            return
        lessons = _session_list(result, "lessons")
        validate_lesson_case_ids(lessons, train_case_ids)
        services.store.append(
            "ExtensionStateChanged",
            services.op("deferred", obligation_id, "lessons"),
            {
                "namespace": "autosaddler.lessons",
                "schema_version": "autosaddler-lessons/v1",
                "candidate_id": candidate_id,
                "owning_iteration": owning_iteration,
                "lessons": lessons,
            },
        )
        if self.after_lessons is not None:
            self.after_lessons(obligation_id, obligation, lessons, services)
        services.store.append(
            "DeferredWorkCompleted",
            services.op("deferred", obligation_id, "complete"),
            {"obligation_id": obligation_id, "candidate_id": candidate_id},
        )


_REFLECTION_CONTEXT_KEYS = (
    "parent_candidate_id",
    "working_parent_candidate_id",
    "selection_parent_ids",
    "component_sources",
    "selection_rationale",
    "train_before_aggregate",
    "train_after_aggregate",
    "train_before_case_scores",
    "train_after_case_scores",
    "accepted_by_minibatch_gate",
    "parent_development_aggregate",
    "candidate_development_aggregate",
    "changed_components",
    "updates",
    "diagnosis",
    "acceptance_reason",
)


# --- final selection --------------------------------------------------------------------------------------------


class BestOnDevelopment:
    """Final selection: the accepted version with the best development score."""

    name = "best_on_development"

    def __init__(self, ranking: MeanDevelopmentRanking) -> None:
        self.ranking = ranking

    def select(self, services: Services) -> FinalChoice:
        state = services.state()
        candidates = []
        for candidate_id in state.accepted_candidate_ids:
            evaluations = [
                evaluation
                for evaluation in state.evaluations.values()
                if evaluation.candidate_id == candidate_id and evaluation.split == "development"
            ]
            if evaluations:
                candidates.append((state.candidates[candidate_id], evaluations[-1]))
        candidate, evaluation = self.ranking.select(candidates)
        if evaluation.aggregate_score is None:
            raise ValueError("Selected development evaluation has no valid aggregate")
        return FinalChoice(candidate=candidate, evaluation=evaluation, score=evaluation.aggregate_score)


# --- helpers (kept identical to the V2 engine's) ----------------------------------------------------------------


def selection_plan(result: SessionResult, allowed: tuple[str, ...]) -> CompositionPlan:
    output = result.structured_output
    if output is None:
        raise ValueError("Evolution session produced no structured output")
    parent_ids = _string_list(output.get("parent_ids"), "evolution parent_ids")
    if len(set(parent_ids)) != len(parent_ids) or any(parent_id not in allowed for parent_id in parent_ids):
        raise ValueError("Evolution session must select unique accepted parents")
    sources_value = output.get("component_sources", {})
    if not isinstance(sources_value, Mapping) or any(
        not isinstance(component, str) or not isinstance(source_id, str)
        for component, source_id in sources_value.items()
    ):
        raise TypeError("Evolution component_sources must map component IDs to candidate IDs")
    raw_selections = cast(Mapping[str, str], sources_value)
    selections = {component: source_id for component, source_id in raw_selections.items() if source_id != parent_ids[0]}
    source_ids = set(selections.values())
    if any(source_id not in parent_ids for source_id in source_ids):
        raise ValueError("Every composition source must be declared in parent_ids")
    if set(parent_ids[1:]) != source_ids - {parent_ids[0]}:
        raise ValueError("Every additional composition parent must supply a component")
    rationale_value = output.get("rationale", "Selected an accepted parent without composition.")
    if not isinstance(rationale_value, str) or not rationale_value:
        raise TypeError("Evolution rationale must be a non-empty string")
    return CompositionPlan(parents=parent_ids, selections=dict(selections), overrides={}, rationale=rationale_value)


def selection_failure_reason(result: SessionResult, allowed: tuple[str, ...]) -> str | None:
    try:
        selection_plan(result, allowed)
    except (TypeError, ValueError) as error:
        return str(error)
    return None


def validate_lesson_case_ids(lessons: Sequence[JsonValue], train_case_ids: Sequence[str]) -> None:
    allowed = set(train_case_ids)
    for index, lesson in enumerate(lessons):
        if not isinstance(lesson, Mapping):
            raise TypeError(f"Reflection lesson {index} must be an object")
        evidence_case_ids = lesson.get("evidence_case_ids")
        if not isinstance(evidence_case_ids, list) or any(not isinstance(case_id, str) for case_id in evidence_case_ids):
            raise TypeError(f"Reflection lesson {index} evidence_case_ids must be strings")
        unknown = sorted(set(evidence_case_ids) - allowed)
        if unknown:
            raise ValueError(f"Reflection lesson {index} references non-training case IDs: {unknown}")


def reflection_failure_reason(result: SessionResult, train_case_ids: Sequence[str]) -> str | None:
    try:
        lessons = _session_list(result, "lessons")
        validate_lesson_case_ids(lessons, train_case_ids)
    except (TypeError, ValueError) as error:
        return f"{type(error).__name__}: {error}"
    return None


def _selection_details(iteration: Iteration) -> dict[str, JsonValue]:
    plan: CompositionPlan | None = iteration.maybe("selection")
    if plan is None:
        return {}
    return {"selection_parent_ids": list(plan.parents), "component_sources": dict(plan.selections)}


def _parent_ids(iteration: Iteration) -> tuple[str, ...]:
    plan: CompositionPlan | None = iteration.maybe("selection")
    if plan is not None:
        return plan.parents
    return (iteration.get("working").candidate_id,)


def _case_ids(cases: Sequence[Case]) -> tuple[str, ...]:
    return tuple(case.case_id for case in cases)


def _latest_development_aggregate(services: Services, candidate_id: str) -> float | None:
    evaluations = [
        evaluation
        for evaluation in services.state().evaluations.values()
        if evaluation.candidate_id == candidate_id and evaluation.split == "development"
    ]
    return evaluations[-1].aggregate_score if evaluations else None


def _case_aggregate_scores(evaluation: Evaluation) -> dict[str, float]:
    result: dict[str, float] = {}
    for case_id in evaluation.requested_case_ids:
        scores = [
            observation.score
            for observation in evaluation.observations
            if observation.case_id == case_id and observation.is_valid and observation.score is not None
        ]
        if not scores:
            raise ValueError(f"Evaluation has no valid scores for case {case_id}")
        result[case_id] = sum(scores) / len(scores)
    return result


def _optional_session_mapping(result: SessionResult, key: str) -> Mapping[str, JsonValue]:
    output = result.structured_output
    if not isinstance(output, Mapping):
        raise TypeError("Session output must be an object")
    value = output.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"Session output {key!r} must be an object")
    return cast(Mapping[str, JsonValue], value)


def _optional_session_string(result: SessionResult, *keys: str) -> str:
    output = result.structured_output
    if not isinstance(output, Mapping):
        raise TypeError("Session output must be an object")
    for key in keys:
        value = output.get(key)
        if isinstance(value, str):
            return value
    return ""


def _session_list(result: SessionResult, key: str) -> list[JsonValue]:
    output = result.structured_output
    if output is None or not isinstance(output.get(key), list):
        raise TypeError(f"Session output {key!r} must be a list")
    return cast(list[JsonValue], output[key])


def _string_list(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or any(not isinstance(item, str) for item in value):
        raise TypeError(f"{label} must be a non-empty list of strings")
    return tuple(value)


def _required_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be a boolean")
    return value


def _verdict(value: object) -> PatchVerdict:
    if not isinstance(value, Mapping):
        raise TypeError("Acceptance verdict must be an object")
    compared = _string_list(value.get("compared_case_ids"), "compared case IDs")
    return PatchVerdict(
        before_score=float(value.get("before_score")),
        after_score=float(value.get("after_score")),
        compared_case_ids=compared,
        accepted=_required_bool(value.get("accepted"), "Acceptance verdict accepted"),
        reason=str(value.get("reason", "")),
    )
