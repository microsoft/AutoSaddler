"""ParetoSaddler's objective, gate and final selection, configured under ``optimization``.

```yaml
optimization:
  objective:
    type: score_and_cost
    settings:
      pricing: {input_usd_per_million: 5.0, cached_input_usd_per_million: 0.5, output_usd_per_million: 30.0}
  gate:
    type: pareto_screen
    settings: {draws: 10000, rng_seed: 42, max_accuracy_drop: 0.1, joint_support_threshold: 0.7}  # the defaults
  final_selection:
    type: pareto
    settings: {mode: score}  # pareto | cost | score (default)
```

The gate and the final selection support only the ``score_and_cost`` objective, and the ParetoSaddler method
accepts only them (see ``register``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from autosaddler.v3.core.domain import JsonValue
from autosaddler.v3.methods.paretosaddler.components import FINAL_SELECTIONS
from autosaddler.v3.methods.paretosaddler.cost import Pricing
from autosaddler.v3.methods.paretosaddler.screen import ParetoScreenParameters

if TYPE_CHECKING:
    from autosaddler.v3.config.registry import Registry

SCORE_AND_COST = "score_and_cost"
PARETO_SCREEN = "pareto_screen"
PARETO = "pareto"
SCREEN_KEYS = ("draws", "rng_seed", "max_accuracy_drop", "joint_support_threshold")


@dataclass(frozen=True, slots=True)
class ScoreAndCostObjective:
    """A higher score and a lower task-agent cost are both better; cost is recorded usage priced by ``pricing``."""

    pricing: Pricing
    name = SCORE_AND_COST


@dataclass(frozen=True, slots=True)
class ParetoScreenGate:
    """The Bayesian bootstrap screen: keep a change that is promising (more accurate or cheaper) and safe (bounded
    accuracy loss) with enough joint support. ``parameters`` holds the configured screen settings."""

    parameters: Mapping[str, JsonValue]
    objective: ScoreAndCostObjective
    name = PARETO_SCREEN


@dataclass(frozen=True, slots=True)
class ParetoFinalSelection:
    """Return the archive's current member (``pareto``), its best development score (``score``) or its lowest
    development cost (``cost``)."""

    mode: str
    objective: ScoreAndCostObjective
    name = PARETO


def score_and_cost_objective(settings: Mapping[str, JsonValue]) -> ScoreAndCostObjective:
    extra = sorted(settings.keys() - {"pricing"})
    if extra:
        raise ValueError(f"Invalid keys at optimization.objective.settings for score_and_cost: {extra}")
    if "pricing" not in settings:
        raise ValueError("optimization.objective.settings.pricing is required for score_and_cost")
    return ScoreAndCostObjective(Pricing.from_mapping(settings["pricing"]))


def pareto_screen_gate(settings: Mapping[str, JsonValue], objective: Any) -> ParetoScreenGate:
    unknown = sorted(settings.keys() - set(SCREEN_KEYS))
    if unknown:
        raise ValueError(f"Invalid keys at optimization.gate.settings for pareto_screen: {unknown}")
    # Validated now with a placeholder repetition count; the scenario supplies the real one when the screen runs.
    ParetoScreenParameters(repetitions=1, **settings)  # type: ignore[arg-type]
    return ParetoScreenGate(dict(settings), _objective(objective))


def pareto_final_selection(settings: Mapping[str, JsonValue], objective: Any) -> ParetoFinalSelection:
    extra = sorted(settings.keys() - {"mode"})
    if extra:
        raise ValueError(f"Invalid keys at optimization.final_selection.settings for pareto: {extra}")
    mode = settings.get("mode", "score")
    if mode not in FINAL_SELECTIONS:
        raise ValueError(f"optimization.final_selection.settings.mode must be one of {list(FINAL_SELECTIONS)}")
    return ParetoFinalSelection(str(mode), _objective(objective))


def _objective(objective: Any) -> ScoreAndCostObjective:
    if not isinstance(objective, ScoreAndCostObjective):
        raise ValueError(f"ParetoSaddler policies need the {SCORE_AND_COST} objective")
    return objective


def register(registry: "Registry") -> None:
    """Register the objective, gate, final selection and method type ``paretosaddler``."""
    from autosaddler.v3.config.registry import MethodRegistration, PolicyRegistration

    supported = frozenset({SCORE_AND_COST})
    registry.objectives[SCORE_AND_COST] = score_and_cost_objective
    registry.gates[PARETO_SCREEN] = PolicyRegistration(pareto_screen_gate, supported)
    registry.final_selections[PARETO] = PolicyRegistration(pareto_final_selection, supported)
    registry.methods["paretosaddler"] = MethodRegistration(
        _paretosaddler_method, gates=frozenset({PARETO_SCREEN}), final_selections=frozenset({PARETO})
    )


def _paretosaddler_method(policies, settings: Mapping[str, JsonValue], session_timeouts: Mapping[str, float]):
    from autosaddler.v3.methods.paretosaddler import recipe_from_settings

    return recipe_from_settings(policies, settings, session_timeouts)
