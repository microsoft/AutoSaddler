"""What components see while they run: the services they may call and the current iteration's values."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from autosaddler.v3.core.domain import Candidate, JsonValue
from autosaddler.v3.core.events import operation_id
from autosaddler.v3.core.ports import ScenarioComponents
from autosaddler.v3.core.run_state import RunState
from autosaddler.v3.foundation.evaluations import EvaluationRunner
from autosaddler.v3.foundation.sessions import SessionRunner
from autosaddler.v3.orchestrator.recipe import OUTCOME_SLOT
from autosaddler.v3.storage.local import LocalRunStore


@dataclass(frozen=True, slots=True)
class Services:
    """Shared infrastructure handed to every component."""

    store: LocalRunStore
    scenario: ScenarioComponents
    sessions: SessionRunner
    evaluations: EvaluationRunner

    @property
    def run_id(self) -> str:
        return self.store.run_id

    def op(self, *parts: object) -> str:
        """An operation ID inside this run. Operation IDs make every step idempotent on resume."""
        return operation_id(self.store.run_id, *parts)

    def state(self) -> RunState:
        return RunState.replay(self.store.events())


@dataclass(frozen=True, slots=True)
class Outcome:
    """How an iteration ended.

    ``resulting_candidate`` is the harness version the optimizer carries forward; ``accepted`` says whether it
    is a new accepted version produced by this iteration.
    """

    label: str
    accepted: bool
    resulting_candidate: Candidate
    details: Mapping[str, JsonValue] = field(default_factory=dict)
    # The resulting candidate was chosen by the optimizer state (for example an archive of trade-offs), so an
    # accepted iteration may carry forward another candidate than the one it accepted.
    resulting_from_state: bool = False

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("Outcome label must be non-empty")
        if self.accepted != (self.label == "accepted"):
            raise ValueError("Only an accepted iteration may use the accepted outcome")


class Iteration:
    """Values produced by the steps of one iteration, plus its outcome."""

    def __init__(self, number: int) -> None:
        self.number = number
        self._values: dict[str, Any] = {}
        self._evaluated: list[Candidate] = []
        self._details: dict[str, JsonValue] = {}
        self.early_exit = False

    # -- values --------------------------------------------------------------------------------------------

    def put(self, slot: str, value: Any) -> None:
        if slot == OUTCOME_SLOT:
            raise ValueError("Use finish() or exit_early() to set the outcome")
        self._values[slot] = value

    def get(self, slot: str) -> Any:
        if slot not in self._values:
            raise KeyError(f"Iteration {self.number} has no value for {slot!r}")
        return self._values[slot]

    def maybe(self, slot: str, default: Any = None) -> Any:
        return self._values.get(slot, default)

    def has(self, slot: str) -> bool:
        return slot in self._values

    def produced(self) -> frozenset[str]:
        return frozenset(self._values)

    # -- evaluated candidates ------------------------------------------------------------------------------

    def record_evaluated(self, candidate: Candidate) -> None:
        self._evaluated.append(candidate)

    @property
    def evaluated(self) -> tuple[Candidate, ...]:
        return tuple(self._evaluated)

    # -- completion details --------------------------------------------------------------------------------

    def add_details(self, details: Mapping[str, JsonValue]) -> None:
        """Add fields to the iteration's completion record; state components use this after the outcome is set."""
        overlap = sorted(self._details.keys() & details.keys())
        if overlap:
            raise ValueError(f"Iteration {self.number} completion details are already set: {overlap}")
        self._details.update(details)

    @property
    def details(self) -> Mapping[str, JsonValue]:
        return dict(self._details)

    # -- outcome -------------------------------------------------------------------------------------------

    def finish(self, outcome: Outcome) -> None:
        """Set the outcome after the steps that decide it; later steps still run."""
        if self.has(OUTCOME_SLOT):
            raise ValueError(f"Iteration {self.number} already has an outcome")
        self._values[OUTCOME_SLOT] = outcome

    def exit_early(self, outcome: Outcome) -> None:
        """End the iteration now: the remaining steps are skipped, but the state update still runs."""
        self.finish(outcome)
        self.early_exit = True

    @property
    def outcome(self) -> Outcome | None:
        return self._values.get(OUTCOME_SLOT)
