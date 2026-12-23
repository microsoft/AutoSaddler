"""What the curriculum asks the run to do: sessions and state changes before a batch, and deferred extraction.

Ported from the ActiveSaddler research branch (``core/scheduling.py``), where these types formed an adaptive
task-selection interface of the V2 engine. In V3 they are internal to the ActiveSaddler method: the curriculum
describes the work as steps, and the method's components execute them durably (``components.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypeAlias

from autosaddler.v3.core.domain import (
    ArtifactRef,
    Case,
    JsonValue,
    canonical_json,
    freeze_json_mapping,
    sha256_digest,
)
from autosaddler.v3.core.events import RunEvent, operation_id
from autosaddler.v3.core.policies import TaskSelection
from autosaddler.v3.core.serde import artifact_from
from autosaddler.v3.prompting.models import SessionKind, SessionResult

StatePayload: TypeAlias = Mapping[str, JsonValue]
MAX_SELECTION_STEPS = 8
TASK_SELECTION_CONTEXT_KEY = "task_selection"
PROMPT_OVERLAY_KEY = "prompt_overlay"


@dataclass(frozen=True, slots=True)
class SelectionRequest:
    iteration: int
    train_cases: tuple[Case, ...]
    working_parent_id: str
    selected_parent_id: str
    selection_parent_ids: tuple[str, ...]
    component_sources: Mapping[str, str]
    selection_rationale: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "component_sources", MappingProxyType(dict(self.component_sources)))


@dataclass(frozen=True, slots=True)
class SessionStep:
    """Run one optimizer session and record the state derived from its result."""

    name: str
    kind: SessionKind
    context: Mapping[str, JsonValue]
    stage: str
    validate: Callable[[SessionResult], str | None]
    record: Callable[[SessionResult], StatePayload]
    record_exhausted: Callable[[str], StatePayload] | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.kind or not self.stage:
            raise ValueError("Session steps require a name, kind, and metrics stage")
        object.__setattr__(self, "context", freeze_json_mapping(self.context))


@dataclass(frozen=True, slots=True)
class StateStep:
    """Record a state change that needs no optimizer session."""

    name: str
    payload: StatePayload

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("State steps require a name")
        object.__setattr__(self, "payload", freeze_json_mapping(self.payload))


@dataclass(frozen=True, slots=True)
class NoSelection:
    reason: str


SelectionStep: TypeAlias = "SessionStep | StateStep | TaskSelection | NoSelection"


@dataclass(frozen=True, slots=True)
class IterationFeedback:
    """Training facts of one iteration, recorded with its reflection for the curriculum."""

    iteration: int
    outcome: str
    case_ids: tuple[str, ...]
    working_parent_id: str
    child_id: str | None
    train_before_evaluation_id: str
    train_after_evaluation_id: str | None
    train_before_case_scores: Mapping[str, float]
    train_after_case_scores: Mapping[str, float] | None
    train_before_evidence: ArtifactRef | None
    train_after_evidence: ArtifactRef | None
    diagnosis: str | None
    # The diagnosis session's structured output without its schema version.
    patch_intent: Mapping[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "train_before_case_scores", MappingProxyType(dict(self.train_before_case_scores)))
        if self.train_after_case_scores is not None:
            object.__setattr__(self, "train_after_case_scores", MappingProxyType(dict(self.train_after_case_scores)))
        if self.patch_intent is not None:
            object.__setattr__(self, "patch_intent", freeze_json_mapping(self.patch_intent))


def iteration_feedback_from(value: object) -> IterationFeedback:
    if not isinstance(value, Mapping):
        raise TypeError("Iteration feedback must be an object")
    case_ids = value.get("case_ids")
    if not isinstance(case_ids, list) or any(not isinstance(item, str) for item in case_ids):
        raise TypeError("Iteration feedback case_ids must be strings")
    return IterationFeedback(
        iteration=int(value["iteration"]),
        outcome=str(value["outcome"]),
        case_ids=tuple(case_ids),
        working_parent_id=str(value["working_parent_id"]),
        child_id=_optional_string(value.get("child_id")),
        train_before_evaluation_id=str(value["train_before_evaluation_id"]),
        train_after_evaluation_id=_optional_string(value.get("train_after_evaluation_id")),
        train_before_case_scores=_scores(value.get("train_before_case_scores")),
        train_after_case_scores=(
            _scores(value.get("train_after_case_scores")) if value.get("train_after_case_scores") is not None else None
        ),
        train_before_evidence=_optional_artifact(value.get("train_before_evidence")),
        train_after_evidence=_optional_artifact(value.get("train_after_evidence")),
        diagnosis=_optional_string(value.get("diagnosis")),
        patch_intent=_optional_mapping(value.get("patch_intent")),
    )


@dataclass(frozen=True, slots=True)
class DeferredRequest:
    """One deferred optimizer session requested after reflection."""

    kind: SessionKind
    stage: str
    payload: Mapping[str, JsonValue]

    def __post_init__(self) -> None:
        if not self.kind or not self.stage:
            raise ValueError("Deferred requests require a session kind and metrics stage")
        object.__setattr__(self, "payload", freeze_json_mapping(self.payload))


def deferred_obligation_id(iteration: int, candidate_id: str, kind: str) -> str:
    """The ID of the deferred ``kind`` work scheduled after the reflection on an iteration's candidate."""
    return sha256_digest(canonical_json({"iteration": iteration, "candidate_id": candidate_id, "kind": kind}))


def deferred_state_parts(obligation_id: str) -> tuple[str, ...]:
    """The operation ID parts under which a deferred obligation records its curriculum state, one index each."""
    return ("deferred", obligation_id, "state")


def events_without_state(events: Sequence[RunEvent], run_id: str, parts: Sequence[object]) -> tuple[RunEvent, ...]:
    """``events`` without the state recorded under ``parts``, so a partially recorded result replays identically."""
    prefix = operation_id(run_id, *parts) + ":"
    return tuple(
        event
        for event in events
        if not (event.event_type == "ExtensionStateChanged" and event.operation_id.startswith(prefix))
    )


def _optional_mapping(value: object) -> Mapping[str, JsonValue] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("Iteration feedback patch_intent must be an object")
    return value


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("Iteration feedback string fields must be strings or null")
    return value


def _optional_artifact(value: object) -> ArtifactRef | None:
    return artifact_from(value) if value is not None else None


def _scores(value: object) -> dict[str, float]:
    if not isinstance(value, Mapping) or any(
        not isinstance(key, str) or isinstance(score, bool) or not isinstance(score, (int, float))
        for key, score in value.items()
    ):
        raise TypeError("Iteration feedback case scores must map case IDs to numbers")
    return {str(key): float(score) for key, score in value.items()}
