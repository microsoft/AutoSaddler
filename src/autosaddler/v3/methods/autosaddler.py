"""AutoSaddler as a V3 recipe.

``parent_selection`` chooses how an iteration gets its working harness:

* ``accepted_pool`` (V2, the default): the working harness first, then the training tasks. An evolution session picks
  an accepted candidate (or composes accepted candidates file by file) without seeing the training batch.
* ``latest_node`` (V1): the training tasks first, then a selection session that sees the batch prepares the harness
  by editing the latest candidate that reached the training gate, accepted or declined, as V1's Session 0 did.
"""

from __future__ import annotations

from autosaddler.v3.components.shared import (
    AcceptedPool,
    AgentParentSelection,
    BestOnDevelopment,
    DevelopmentOnAccept,
    FailureDrivenPatch,
    LatestNodePreparation,
    MinibatchRun,
    PolicyBatch,
    Reflection,
    SeedDevelopmentEvaluation,
    SelectionSessionCheck,
    StrictImprovementGate,
)
from autosaddler.v3.core.policies import PolicyBundle
from autosaddler.v3.orchestrator.recipe import Recipe

METHOD = "autosaddler"
PARENT_SELECTIONS = ("accepted_pool", "latest_node")


def autosaddler_recipe(policies: PolicyBundle, *, parent_selection: str = "accepted_pool") -> Recipe:
    if parent_selection not in PARENT_SELECTIONS:
        raise ValueError(f"Unknown AutoSaddler parent selection: {parent_selection}")
    if parent_selection == "latest_node":
        session_context = {"selection_mode": "latest_node"}
        start_steps = (SelectionSessionCheck(), SeedDevelopmentEvaluation())
        working_steps = (PolicyBatch(policies.task_selection), LatestNodePreparation())
    else:
        session_context = {}
        start_steps = (SeedDevelopmentEvaluation(),)
        working_steps = (AgentParentSelection(), PolicyBatch(policies.task_selection))
    return Recipe(
        method=METHOD,
        start=start_steps,
        iteration=(
            *working_steps,
            MinibatchRun(),
            FailureDrivenPatch(session_context),
            StrictImprovementGate(policies.gate),
            DevelopmentOnAccept(policies.development),
        ),
        state=(AcceptedPool(), Reflection(session_context)),
        final=BestOnDevelopment(policies.final_selection),
        # Recorded only for the non-default mode so V2 recipes describe themselves as before.
        parameters={"parent_selection": parent_selection} if parent_selection != "accepted_pool" else {},
    )
