"""AutoSaddler as a V3 recipe.

V3 runs every method in the same order: the working harness first, then the training tasks. AutoSaddler's
parent choice therefore no longer sees the training batch (as in V1). The ``tasks_first`` order reproduces V2,
where the batch is chosen first and passed to the parent-selection session; it exists so that the regression
tests can show that V3 makes the same decisions as V2.
"""

from __future__ import annotations

from typing import Literal

from autosaddler.v3.components.shared import (
    AcceptedPool,
    AgentParentSelection,
    BestOnDevelopment,
    DevelopmentOnAccept,
    FailureDrivenPatch,
    MinibatchRun,
    PolicyBatch,
    Reflection,
    SeedDevelopmentEvaluation,
    StrictImprovementGate,
)
from autosaddler.v3.core.policies import PolicyBundle
from autosaddler.v3.orchestrator.recipe import Recipe

METHOD = "autosaddler"
StepOrder = Literal["harness_first", "tasks_first"]
STEP_ORDERS: tuple[StepOrder, ...] = ("harness_first", "tasks_first")


def autosaddler_recipe(policies: PolicyBundle, *, step_order: StepOrder = "harness_first") -> Recipe:
    if step_order not in STEP_ORDERS:
        raise ValueError(f"Unknown AutoSaddler step order {step_order!r}; expected one of {list(STEP_ORDERS)}")
    working_harness = AgentParentSelection()
    training_tasks = PolicyBatch(policies.task_selection)
    first, second = (
        (working_harness, training_tasks) if step_order == "harness_first" else (training_tasks, working_harness)
    )
    return Recipe(
        method=METHOD,
        start=(SeedDevelopmentEvaluation(),),
        iteration=(
            first,
            second,
            MinibatchRun(),
            FailureDrivenPatch(),
            StrictImprovementGate(policies.acceptance),
            DevelopmentOnAccept(policies.development),
        ),
        state=(AcceptedPool(), Reflection()),
        final=BestOnDevelopment(policies.ranking),
        parameters={"step_order": step_order},
    )
