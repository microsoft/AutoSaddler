"""AutoSaddler as a V3 recipe.

V3 runs every method in the same order: the working harness first, then the training tasks. AutoSaddler's
parent choice therefore no longer sees the training batch (as in V1).
"""

from __future__ import annotations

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


def autosaddler_recipe(policies: PolicyBundle) -> Recipe:
    return Recipe(
        method=METHOD,
        start=(SeedDevelopmentEvaluation(),),
        iteration=(
            AgentParentSelection(),
            PolicyBatch(policies.task_selection),
            MinibatchRun(),
            FailureDrivenPatch(),
            StrictImprovementGate(policies.acceptance),
            DevelopmentOnAccept(policies.development),
        ),
        state=(AcceptedPool(), Reflection()),
        final=BestOnDevelopment(policies.ranking),
    )
