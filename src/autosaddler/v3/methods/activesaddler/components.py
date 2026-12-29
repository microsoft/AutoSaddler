"""ActiveSaddler's components: they execute the curriculum's steps durably and feed it each iteration's results.

The research branch ran these steps from the V2 engine (``core/scheduling_runner.py``). Here they are an iteration
step, a state component, and hooks on the shared components; operation IDs and recorded payloads are unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

from autosaddler.v3.core.domain import ArtifactRef, Candidate, Evaluation, JsonValue
from autosaddler.v3.core.events import RunEvent
from autosaddler.v3.core.policies import TaskSelection
from autosaddler.v3.core.ports import CompositionPlan
from autosaddler.v3.core.serde import record
from autosaddler.v3.foundation.sessions import SessionRetriesExhausted
from autosaddler.v3.methods.activesaddler.curriculum import (
    CURRICULUM_NAMESPACE,
    CURRICULUM_PROMPT_OVERLAY,
    ActiveSaddlerCurriculum,
    CurriculumState,
)
from autosaddler.v3.methods.activesaddler.steps import (
    MAX_SELECTION_STEPS,
    PROMPT_OVERLAY_KEY,
    TASK_SELECTION_CONTEXT_KEY,
    DeferredRequest,
    IterationFeedback,
    NoSelection,
    SelectionRequest,
    SessionStep,
    StatePayload,
    StateStep,
    deferred_obligation_id,
    deferred_state_parts,
    events_without_state,
    iteration_feedback_from,
)
from autosaddler.v3.orchestrator.context import Iteration, Outcome, Services
from autosaddler.v3.prompting.models import SessionResult

FEEDBACK_KEY = "task_selection_feedback"


class CurriculumBatch:
    """Training tasks: the curriculum decides whether to draw unseen cases or pull a failure-pattern arm.

    It runs after the working harness is chosen, so its sessions see that harness. When no case can be selected,
    the iteration ends with the outcome ``no_selectable_cases``.
    """

    name = "curriculum_batch"
    role = "training_tasks"
    requires = frozenset({"selection", "base", "working"})
    provides = frozenset({"batch"})

    def __init__(self, curriculum: ActiveSaddlerCurriculum) -> None:
        self.curriculum = curriculum

    async def run(self, iteration: Iteration, services: Services) -> None:
        plan: CompositionPlan = iteration.get("selection")
        base: Candidate = iteration.get("base")
        working: Candidate = iteration.get("working")
        request = SelectionRequest(
            iteration=iteration.number,
            train_cases=services.scenario.train_cases,
            working_parent_id=working.candidate_id,
            selected_parent_id=base.candidate_id,
            selection_parent_ids=plan.parents,
            component_sources=plan.selections,
            selection_rationale=plan.rationale,
        )
        sampled = await self._select(request, services)
        if isinstance(sampled, NoSelection):
            iteration.record_evaluated(working)
            iteration.exit_early(
                Outcome(
                    label="no_selectable_cases",
                    accepted=False,
                    resulting_candidate=base,
                    details={"no_selection_reason": sampled.reason},
                )
            )
            return
        cases_by_id = {case.case_id: case for case in services.scenario.train_cases}
        iteration.put("batch", tuple(cases_by_id[case_id] for case_id in sampled))

    async def _select(self, request: SelectionRequest, services: Services) -> tuple[str, ...] | NoSelection:
        number = request.iteration
        batch_operation = services.op("iteration", number, "batch")
        executed: set[str] = set()
        for _ in range(MAX_SELECTION_STEPS):
            batch_event = services.store.find("BatchSampled", batch_operation)
            if batch_event is not None:
                return _case_ids(batch_event.payload.get("case_ids"))
            step = self.curriculum.next_selection_step(services.store.events(), request)
            if isinstance(step, TaskSelection):
                services.store.append(
                    "BatchSampled",
                    batch_operation,
                    {"iteration": number, "case_ids": list(step.case_ids), "provenance": step.provenance},
                )
                continue
            if isinstance(step, NoSelection):
                return step
            state_operation = services.op("iteration", number, "selection", step.name)
            if step.name in executed or services.store.find("ExtensionStateChanged", state_operation) is not None:
                raise RuntimeError(f"ActiveSaddler repeated selection step {step.name!r} in iteration {number}")
            executed.add(step.name)
            if isinstance(step, StateStep):
                state = step.payload
            else:
                state = await self._session_state(step, number, request.working_parent_id, services)
            services.store.append("ExtensionStateChanged", state_operation, _namespaced(state))
        raise RuntimeError(f"ActiveSaddler exceeded {MAX_SELECTION_STEPS} selection steps in iteration {number}")

    async def _session_state(
        self, step: SessionStep, number: int, candidate_id: str, services: Services
    ) -> StatePayload:
        try:
            result = await services.sessions.ensure(
                logical_operation_id=services.op("iteration", number, step.name),
                spec=services.scenario.prompt_pack.session(step.kind, with_overlay(step.context)),
                source_workspace=None,
                result_validator=step.validate,
                metrics_context={"stage": step.stage, "iteration": number, "candidate_id": candidate_id},
            )
        except SessionRetriesExhausted as error:
            if step.record_exhausted is None:
                raise
            return step.record_exhausted(str(error))
        return step.record(result)


class CurriculumUpdates:
    """State: record all-pass arm observations, and extract failure patterns after each reflection.

    Pattern extraction is deferred work scheduled by the reflection hooks: ``ActiveSaddlerHooks.after_lessons`` once
    the reflection's lessons exist, and ``ActiveSaddlerHooks.after_abandoned`` (with no lessons) when the reflection
    is abandoned. The orchestrator runs it after the reflection.
    """

    name = "curriculum_updates"
    requires = frozenset({"working", "batch", "before_evaluation"})

    def __init__(self, curriculum: ActiveSaddlerCurriculum) -> None:
        self.curriculum = curriculum
        self.deferred_handlers = {"extract_patterns": self._extract}

    async def update(self, iteration: Iteration, services: Services) -> None:
        outcome = iteration.outcome
        if outcome is None or outcome.label != "no_training_failures":
            return
        working: Candidate = iteration.get("working")
        before: Evaluation = iteration.get("before_evaluation")
        feedback = IterationFeedback(
            iteration=iteration.number,
            outcome="no_training_failures",
            case_ids=tuple(case.case_id for case in iteration.get("batch")),
            working_parent_id=working.candidate_id,
            child_id=None,
            train_before_evaluation_id=before.evaluation_id,
            train_after_evaluation_id=None,
            train_before_case_scores=case_scores(before),
            train_after_case_scores=None,
            train_before_evidence=None,
            train_after_evidence=None,
            diagnosis=None,
        )
        parts = ("iteration", iteration.number, "feedback")
        _record_changes(
            services, parts, self.curriculum.iteration_changes(_events_without_state(services, parts), feedback)
        )

    async def _extract(self, obligation_id: str, obligation: Mapping[str, object], services: Services) -> None:
        payload = obligation.get("task_selection")
        if not isinstance(payload, Mapping):
            raise TypeError("Pattern extraction requires a task_selection payload")
        request = DeferredRequest(
            kind=str(obligation.get("session_kind", "")),
            stage=str(obligation.get("stage", "")),
            payload=cast(Mapping[str, JsonValue], payload),
        )
        candidate_id = str(obligation.get("candidate_id", ""))
        parts = deferred_state_parts(obligation_id)
        # Exclude this obligation's own state so a partially recorded result replays identically. The curriculum
        # prompt pack renders the session's curriculum files from the same events (``CurriculumPromptPack``).
        events = _events_without_state(services, parts)
        spec = services.scenario.prompt_pack.session(
            request.kind, with_overlay(self.curriculum.deferred_context(events, request))
        )
        try:
            result = await services.sessions.ensure(
                logical_operation_id=services.op("deferred", obligation_id, request.kind),
                spec=spec,
                source_workspace=None,
                result_validator=lambda value: self.curriculum.deferred_failure_reason(events, request, value),
                metrics_context={
                    "stage": request.stage,
                    "iteration": cast(int, obligation.get("owning_iteration")),
                    "candidate_id": candidate_id,
                },
            )
        except SessionRetriesExhausted as error:
            _record_changes(services, parts, self.curriculum.deferred_exhausted_changes(events, request, str(error)))
            services.store.append(
                "DeferredWorkAbandoned",
                services.op("deferred", obligation_id, "abandon"),
                {"obligation_id": obligation_id, "candidate_id": candidate_id, "reason": str(error)},
            )
            return
        _record_changes(services, parts, self.curriculum.deferred_changes(events, request, result))
        services.store.append(
            "DeferredWorkCompleted",
            services.op("deferred", obligation_id, "complete"),
            {"obligation_id": obligation_id, "candidate_id": candidate_id},
        )


class ActiveSaddlerHooks:
    """The context ActiveSaddler adds to the shared components' sessions, and its reflection follow-up."""

    def __init__(self, curriculum: ActiveSaddlerCurriculum, *, reflection_context: bool) -> None:
        self.curriculum = curriculum
        self.reflection_context = reflection_context

    def evolve_context(self, iteration: Iteration, services: Services) -> Mapping[str, JsonValue]:
        # The batch is not sampled yet when the working harness is chosen.
        return {"train_case_ids": [], **self.diagnosis_context(iteration, services)}

    def diagnosis_context(self, iteration: Iteration, services: Services) -> Mapping[str, JsonValue]:
        return {
            TASK_SELECTION_CONTEXT_KEY: overlaid(
                self.curriculum.prompt_context(services.store.events(), iteration.number)
            )
        }

    def reflection_obligation(self, iteration: Iteration, services: Services) -> Mapping[str, JsonValue]:
        """The iteration's training facts, recorded with the reflection for pattern extraction."""
        before: Evaluation = iteration.get("before_evaluation")
        after: Evaluation = iteration.get("after_evaluation")
        diagnosis: SessionResult = iteration.get("diagnosis")
        evidence: ArtifactRef = iteration.get("evidence")
        patch_intent = diagnosis.structured_output
        feedback = IterationFeedback(
            iteration=iteration.number,
            outcome="accepted" if iteration.get("verdict").accepted else "declined",
            case_ids=tuple(case.case_id for case in iteration.get("batch")),
            working_parent_id=iteration.get("working").candidate_id,
            child_id=iteration.get("child").candidate_id,
            train_before_evaluation_id=before.evaluation_id,
            train_after_evaluation_id=after.evaluation_id,
            train_before_case_scores=case_scores(before),
            train_after_case_scores=case_scores(after),
            train_before_evidence=evidence,
            train_after_evidence=services.scenario.evidence_builder.build(after),
            diagnosis=_optional_string(diagnosis, "diagnosis"),
            patch_intent=(
                {key: value for key, value in patch_intent.items() if key != "schema_version"}
                if patch_intent is not None
                else None
            ),
        )
        return {FEEDBACK_KEY: record(feedback)}

    def reflection_session(self, obligation: Mapping[str, object], services: Services) -> Mapping[str, JsonValue]:
        """A compact view of how the reflected iteration's batch was chosen (an intentional V3 addition)."""
        if not self.reflection_context:
            return {}
        number = cast(int, obligation.get("owning_iteration"))
        events = services.store.events()
        state = CurriculumState.replay(events)
        context = dict(self.curriculum.prompt_context(events, number))
        decision = state.decisions.get(number)
        if decision is not None:
            context["arm_decision"] = {
                key: decision.get(key) for key in ("requested_action", "action", "rationale", "fallback_reason")
            }
        pulled = context.get("pulled_arm_id")
        arm = _sampled_arm(events, number, pulled) if isinstance(pulled, str) else None
        if arm is not None:
            # The pulled arm as the BatchSampled record shows it: its cases in training order.
            context["pulled_arm"] = {
                "pattern_id": pulled,
                "label": arm.get("label"),
                "case_ids": arm.get("case_ids"),
            }
        return {TASK_SELECTION_CONTEXT_KEY: overlaid(context)}

    def after_abandoned(
        self, reflection_obligation_id: str, reflection: Mapping[str, object], services: Services
    ) -> None:
        """Schedule pattern extraction for an iteration whose reflection was abandoned, without lessons.

        The extraction (or, if it is abandoned too, its fallback) also records the post-patch observations of the
        arms the batch overlapped, so an abandoned reflection loses only its lessons. The research branch scheduled
        nothing, and the iteration's failures and arm observations were lost.
        """
        self.after_lessons(reflection_obligation_id, reflection, (), services)

    def after_lessons(
        self,
        reflection_obligation_id: str,
        reflection: Mapping[str, object],
        lessons: Sequence[JsonValue],
        services: Services,
    ) -> None:
        """Schedule pattern extraction for the reflected iteration, once its lessons exist."""
        feedback = reflection.get(FEEDBACK_KEY)
        if feedback is None:
            return
        request = self.curriculum.after_reflection(services.store.events(), iteration_feedback_from(feedback), lessons)
        if request is None:
            return
        owning_iteration = cast(int, reflection.get("owning_iteration"))
        candidate_id = str(reflection.get("candidate_id", ""))
        obligation_id = deferred_obligation_id(owning_iteration, candidate_id, request.kind)
        services.store.append(
            "DeferredWorkScheduled",
            services.op("deferred", reflection_obligation_id, "schedule", request.kind),
            {
                "obligation_id": obligation_id,
                "owning_iteration": owning_iteration,
                "candidate_id": candidate_id,
                "session_kind": request.kind,
                "stage": request.stage,
                "task_selection": cast(JsonValue, request.payload),
            },
        )


def overlaid(selection: Mapping[str, JsonValue]) -> JsonValue:
    """The task-selection context, naming the prompt overlay that renders it."""
    if PROMPT_OVERLAY_KEY in selection:
        raise ValueError(f"Task-selection prompt context must not set its own {PROMPT_OVERLAY_KEY!r}")
    return {**selection, PROMPT_OVERLAY_KEY: CURRICULUM_PROMPT_OVERLAY}


def with_overlay(context: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    selection = context.get(TASK_SELECTION_CONTEXT_KEY, {})
    if not isinstance(selection, Mapping):
        raise TypeError(f"Session context {TASK_SELECTION_CONTEXT_KEY!r} must be an object")
    return {**context, TASK_SELECTION_CONTEXT_KEY: overlaid(selection)}


def case_scores(evaluation: Evaluation) -> dict[str, float]:
    """Mean valid score of each requested case."""
    scores: dict[str, float] = {}
    for case_id in evaluation.requested_case_ids:
        values = [
            observation.score
            for observation in evaluation.observations
            if observation.case_id == case_id and observation.is_valid and observation.score is not None
        ]
        if not values:
            raise ValueError(f"Evaluation has no valid scores for case {case_id}")
        scores[case_id] = sum(values) / len(values)
    return scores


def _record_changes(services: Services, parts: tuple[object, ...], changes: Sequence[StatePayload]) -> None:
    # On resume the store returns a change already recorded, after checking that its payload is the same.
    for index, change in enumerate(changes):
        services.store.append("ExtensionStateChanged", services.op(*parts, index), _namespaced(change))


def _events_without_state(services: Services, parts: tuple[object, ...]) -> tuple[RunEvent, ...]:
    return events_without_state(services.store.events(), services.store.run_id, parts)


def _namespaced(state: StatePayload) -> dict[str, Any]:
    if "namespace" in state:
        raise ValueError("Curriculum state payloads must not set their own namespace")
    return {"namespace": CURRICULUM_NAMESPACE, **state}


def _sampled_arm(events: Sequence[RunEvent], iteration: int, pattern_id: str) -> Mapping[str, JsonValue] | None:
    """The arm record of the iteration's BatchSampled provenance."""
    for event in events:
        if event.event_type != "BatchSampled" or event.payload.get("iteration") != iteration:
            continue
        provenance = event.payload.get("provenance")
        arms = provenance.get("arms") if isinstance(provenance, Mapping) else None
        for arm in arms if isinstance(arms, list) else ():
            if isinstance(arm, Mapping) and arm.get("pattern_id") == pattern_id:
                return arm
    return None


def _case_ids(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or any(not isinstance(item, str) for item in value):
        raise TypeError("sampled case_ids must be a non-empty list of strings")
    return tuple(value)


def _optional_string(result: SessionResult, key: str) -> str:
    """The session's string output ``key``, or ``""`` (as the reflection records the diagnosis)."""
    output = result.structured_output
    if not isinstance(output, Mapping):
        raise TypeError("Session output must be an object")
    value = output.get(key)
    return value if isinstance(value, str) else ""
