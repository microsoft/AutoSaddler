"""Recipes: a method is an ordered list of components that fill the roles of the general process.

A recipe is plain data. The orchestrator checks it before any model call: every input a step needs is
produced by an earlier step, step names are unique, and each deferred-work kind has exactly one handler.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from autosaddler.v3.core.domain import Candidate, Evaluation

if TYPE_CHECKING:
    from autosaddler.v3.orchestrator.context import Iteration, Services

# The roles a component can fill inside one iteration, in the order of the general process.
# A recipe may reorder or omit them; the orchestrator only checks that inputs are produced before use.
ITERATION_ROLES = (
    "working_harness",
    "training_tasks",
    "evidence",
    "harness_update",
    "gate",
    "development",
)

# Slot every recipe must be able to produce: the iteration's outcome (set by a step or by an early exit).
OUTCOME_SLOT = "outcome"

DeferredHandler = Callable[[str, Mapping[str, object], "Services"], Awaitable[None]]


class RecipeError(ValueError):
    """A recipe is not runnable."""


@runtime_checkable
class IterationStep(Protocol):
    """A component that fills one role inside an iteration."""

    name: str
    role: str
    requires: frozenset[str]
    provides: frozenset[str]

    async def run(self, iteration: "Iteration", services: "Services") -> None: ...


@runtime_checkable
class StartStep(Protocol):
    """A component that runs once when the run starts or resumes, before any iteration."""

    name: str

    async def run(self, services: "Services") -> None: ...


@runtime_checkable
class StateComponent(Protocol):
    """A component that updates the optimizer state after every iteration, including early exits.

    It may also own deferred work (for example reflection) that the orchestrator runs before the next
    iteration.
    """

    name: str
    requires: frozenset[str]
    deferred_handlers: Mapping[str, DeferredHandler]

    async def update(self, iteration: "Iteration", services: "Services") -> None: ...


@dataclass(frozen=True, slots=True)
class FinalChoice:
    candidate: Candidate
    evaluation: Evaluation
    score: float


@runtime_checkable
class FinalSelection(Protocol):
    name: str

    def select(self, services: "Services") -> FinalChoice: ...


@dataclass(frozen=True, slots=True)
class Recipe:
    method: str
    iteration: tuple[IterationStep, ...]
    final: FinalSelection
    state: tuple[StateComponent, ...] = ()
    start: tuple[StartStep, ...] = ()
    # Free-form description of how the recipe was parameterized, recorded with the run.
    parameters: Mapping[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.method:
            raise RecipeError("A recipe needs a method name")
        if not self.iteration:
            raise RecipeError(f"Recipe {self.method!r} has no iteration steps")
        names = [step.name for step in (*self.start, *self.iteration, *self.state)] + [self.final.name]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise RecipeError(f"Recipe {self.method!r} repeats step names: {duplicates}")
        produced: set[str] = set()
        for position, step in enumerate(self.iteration):
            if step.role not in ITERATION_ROLES:
                raise RecipeError(
                    f"Recipe {self.method!r} step {step.name!r} has unknown role {step.role!r}; "
                    f"expected one of {list(ITERATION_ROLES)}"
                )
            missing = sorted(step.requires - produced)
            if missing:
                raise RecipeError(
                    f"Recipe {self.method!r} step {position + 1} ({step.role}: {step.name}) needs {missing}, "
                    "which no earlier step produces"
                )
            produced |= step.provides
        if OUTCOME_SLOT not in produced:
            raise RecipeError(f"Recipe {self.method!r} has no step that decides the iteration outcome")
        for component in self.state:
            missing = sorted(component.requires - produced)
            if missing:
                raise RecipeError(
                    f"Recipe {self.method!r} state component {component.name!r} needs {missing}, "
                    "which no iteration step produces"
                )
        handled: dict[str, str] = {}
        for component in self.state:
            for kind in component.deferred_handlers:
                if kind in handled:
                    raise RecipeError(
                        f"Recipe {self.method!r} deferred work {kind!r} is handled by both "
                        f"{handled[kind]!r} and {component.name!r}"
                    )
                handled[kind] = component.name

    def deferred_handlers(self) -> dict[str, DeferredHandler]:
        return {kind: handler for component in self.state for kind, handler in component.deferred_handlers.items()}

    def describe(self) -> dict[str, object]:
        """A JSON-compatible description of the recipe, recorded with the run."""
        return {
            "schema_version": "autosaddler-v3-recipe/v1",
            "method": self.method,
            "start": [step.name for step in self.start],
            "iteration": [{"role": step.role, "component": step.name} for step in self.iteration],
            "state": [component.name for component in self.state],
            "final": self.final.name,
            "parameters": dict(self.parameters),
        }
