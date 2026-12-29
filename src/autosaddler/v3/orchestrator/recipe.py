"""Recipes: a method is an ordered list of components that fill the roles of the general process.

A recipe is plain data. The orchestrator checks it before any model call: every input a step needs is
produced by an earlier step, step names are unique, and each deferred-work kind has exactly one handler.

A recipe may also add session kinds of its own (with their timeouts), offer a scenario plugin a support object for
the plugin's own variant of its components (``method_support``; the variant is the one way a plugin gives a method
benchmark-specific behaviour, see ``adapt_scenario``), wrap the prompt pack of a benchmark without such a variant
with a prompt overlay that adds the method's prompts, record method-specific provenance with the run (an overlay may
record its own, given the benchmark it wraps), and name optional scenario features it needs (checked when the run is
configured).
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from autosaddler.v3.core.domain import Candidate, Evaluation, JsonValue

if TYPE_CHECKING:
    from autosaddler.v3.core.ports import PromptPack, ScenarioComponents
    from autosaddler.v3.orchestrator.context import Iteration, Services
    from autosaddler.v3.storage.local import LocalRunStore, ProjectionExtension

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

# Session kinds every benchmark prompt pack renders; a recipe that needs others declares them with their timeouts.
BASE_SESSION_KINDS = frozenset({"evolve", "select", "diagnose_patch", "reflect"})

# The optional features of ``ScenarioComponents`` (its boolean fields) a recipe can require.
SCENARIO_FEATURES = frozenset({"selection_session", "task_agent_usage"})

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


@runtime_checkable
class PromptOverlay(Protocol):
    """Adds a method's prompts to a benchmark's prompt pack.

    ``wrap`` returns the prompt pack every component of the run uses. The overlay may change the sessions the
    benchmark renders and render the session kinds the recipe adds; it may read the run's events and artifacts.
    """

    name: str

    def wrap(self, prompt_pack: "PromptPack", store: "LocalRunStore") -> "PromptPack": ...


@runtime_checkable
class RecordedPromptOverlay(Protocol):
    """A prompt overlay whose provenance depends on the benchmark it wraps (for example, the compositions it extends).

    Recorded only for a benchmark the overlay wraps, one without a variant for the method (``uses_prompt_overlay``).
    """

    def resolved_entities(
        self, scenario: "ScenarioComponents"
    ) -> Mapping[str, str | Mapping[str, JsonValue]]: ...


@dataclass(frozen=True, slots=True)
class FinalChoice:
    candidate: Candidate
    evaluation: Evaluation
    score: float
    # Extra fields recorded in ``result.json`` and ``RunCompleted`` (for example a set of trade-off candidates).
    result_details: Mapping[str, JsonValue] = field(default_factory=dict)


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
    # Session kinds the recipe adds to BASE_SESSION_KINDS, with their timeouts in seconds.
    session_timeouts: Mapping[str, float] = field(default_factory=dict)
    prompt_overlay: PromptOverlay | None = None
    # Method-specific provenance (for example the method's prompt sources), recorded with the run.
    resolved_entities: Mapping[str, str | Mapping[str, JsonValue]] = field(default_factory=dict)
    # The session kinds the recipe runs, recorded with the run. Empty means the default: the parent-selection kind,
    # diagnose_patch and reflect, followed by the kinds in ``session_timeouts``.
    session_kinds: tuple[str, ...] = ()
    # Optional ``ScenarioComponents`` features the recipe needs (for example ``task_agent_usage``).
    scenario_features: frozenset[str] = frozenset()
    # Passed to the benchmark's ``method_variant``: what the method gives a benchmark that adapts itself to the
    # method (for example the method's records or prompt assets). ``None``: no benchmark variant is used.
    method_support: object | None = None
    # The method's additions to ``snapshot.json`` and ``evolution_dag.json`` (a storage ``ProjectionExtension``).
    store_projection: ProjectionExtension | None = None
    # Extra ``IterationStarted`` fields, recorded once when the iteration starts (for example its working harness).
    iteration_started_details: Callable[[Services], Mapping[str, JsonValue]] | None = None
    # Resume an iteration that started before an interruption even if the budget is now spent (the iteration's own
    # spending counts toward the budget). By default every iteration, resumed or not, passes the budget check.
    resume_started_iterations: bool = False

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
        redefined = sorted(self.session_timeouts.keys() & BASE_SESSION_KINDS)
        if redefined:
            raise RecipeError(f"Recipe {self.method!r} redefines base session kinds: {redefined}")
        invalid = sorted(
            kind
            for kind, timeout in self.session_timeouts.items()
            if not kind
            or isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        )
        if invalid:
            raise RecipeError(f"Recipe {self.method!r} session kinds need positive, finite timeouts: {invalid}")
        if self.session_kinds:
            unknown = sorted(set(self.session_kinds) - BASE_SESSION_KINDS - self.session_timeouts.keys())
            if unknown:
                raise RecipeError(f"Recipe {self.method!r} records session kinds without timeouts: {unknown}")
            unrecorded = sorted(self.session_timeouts.keys() - set(self.session_kinds))
            if unrecorded:
                raise RecipeError(f"Recipe {self.method!r} does not record its session kinds: {unrecorded}")
            if len(set(self.session_kinds)) != len(self.session_kinds):
                raise RecipeError(f"Recipe {self.method!r} repeats session kinds")
        unknown_features = sorted(self.scenario_features - SCENARIO_FEATURES)
        if unknown_features:
            raise RecipeError(
                f"Recipe {self.method!r} needs unknown scenario features {unknown_features}; "
                f"known: {sorted(SCENARIO_FEATURES)}"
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
        description: dict[str, object] = {
            "schema_version": "autosaddler-v3-recipe/v1",
            "method": self.method,
            "start": [step.name for step in self.start],
            "iteration": [{"role": step.role, "component": step.name} for step in self.iteration],
            "state": [component.name for component in self.state],
            "final": self.final.name,
            "parameters": dict(self.parameters),
        }
        # Recorded only when used, so recipes without them describe themselves as before.
        if self.session_timeouts:
            description["session_kinds"] = sorted(self.session_timeouts)
        if self.prompt_overlay is not None:
            description["prompt_overlay"] = self.prompt_overlay.name
        return description


def adapt_scenario(scenario: "ScenarioComponents", recipe: Recipe) -> "ScenarioComponents":
    """The benchmark's own variant of its components for the recipe's method, when it has one.

    Idempotent: the variant is asked for once. Components already adapted to the method are returned unchanged, and
    components whose variant declined the method are returned without it. A benchmark without a variant (or a
    recipe without ``method_support``) keeps its components; the recipe's prompt overlay then applies instead
    (see ``uses_prompt_overlay``).

    Components that name the only method they run with (``required_method``) are rejected for any other method;
    every run's components pass through here (``build_runtime`` and the orchestrator).
    """
    if scenario.required_method is not None and scenario.required_method != recipe.method:
        raise ValueError(
            f"{scenario.name!r} with these settings runs only with method {scenario.required_method!r}, "
            f"not {recipe.method!r}"
        )
    if scenario.method == recipe.method or recipe.method_support is None or scenario.method_variant is None:
        return scenario
    variant = scenario.method_variant(recipe.method, recipe.method_support)
    if variant is None:
        return replace(scenario, method_variant=None)
    return replace(variant, method=recipe.method, method_variant=None)


def uses_prompt_overlay(scenario: "ScenarioComponents", recipe: Recipe) -> bool:
    """The prompt overlay applies to benchmarks that do not render the method's sessions themselves."""
    return recipe.prompt_overlay is not None and scenario.method != recipe.method
