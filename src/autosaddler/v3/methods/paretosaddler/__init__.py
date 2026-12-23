"""ParetoSaddler as a V3 recipe: optimize task quality and task-agent cost together.

Each iteration (in this order):

1. ``archive_current``: the working harness is the current member of the archive, the newest candidate that no other
   development-evaluated candidate dominates on (development score, mean task-agent cost). No session chooses it.
2. ``policy_batch``: the shuffled training batch.
3. ``archive_preparation``: from the second iteration, a ``prepare`` session may edit the current candidate before it
   is measured, using the batch and the other archive members as donors (it uses the batch, so it comes after it).
4. ``minibatch_run_without_early_exit``: the batch is run even when every task succeeds, because a cheaper harness
   is an improvement too. The run fails here if an observation has no positive task-agent cost (the screen needs
   them all).
5. ``failure_driven_patch``: the shared diagnosis and patch session (rendered from the Pareto methodology).
6. ``quality_cost_screen``: the Bayesian bootstrap screen promotes the child when it is promising (more accurate or
   cheaper) and safe (bounded accuracy loss) with enough joint support.
7. ``development_on_promotion``: a promoted child is evaluated on the development set (once per candidate) and the
   archive is recomputed; the iteration carries forward the archive's current member.

The run's policies (``policies``) configure it: the ``score_and_cost`` objective prices the task agent's recorded
model usage (see ``cost``); the ``pareto_screen`` gate holds the screen settings; the ``pareto`` final selection
returns the archive's current member (``pareto``), its best development score (``score``, the default) or its lowest
cost (``cost``), and records the archive in the result. The method accepts only these (see ``policies``).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping

from autosaddler.v3.components.shared import (
    AcceptedPool,
    FailureDrivenPatch,
    PolicyBatch,
    Reflection,
    SeedDevelopmentEvaluation,
)
from autosaddler.v3.core.domain import JsonValue
from autosaddler.v3.core.policies import PolicyBundle
from autosaddler.v3.methods.paretosaddler.components import (
    PREPARATION_KIND,
    ArchiveCurrent,
    ArchivePreparation,
    ArchiveRecord,
    ArchiveSelection,
    DevelopmentOnPromotion,
    PricedMinibatchRun,
    QualityCostScreen,
    SeedArchive,
    latest_archive,
    reflection_preparation,
    reflection_session_preparation,
)
from autosaddler.v3.methods.paretosaddler.policies import (
    SCREEN_KEYS,
    ParetoFinalSelection,
    ParetoScreenGate,
    ScoreAndCostObjective,
)
from autosaddler.v3.methods.paretosaddler.prompts import ParetoPromptOverlay
from autosaddler.v3.methods.paretosaddler.records import ParetoRecords
from autosaddler.v3.methods.paretosaddler.screen import ParetoScreenParameters
from autosaddler.v3.orchestrator.context import Services
from autosaddler.v3.orchestrator.recipe import PromptOverlay, Recipe

METHOD = "paretosaddler"
_DEFAULT_OVERLAY = object()


def paretosaddler_recipe(
    policies: PolicyBundle,
    *,
    prepare_timeout_seconds: float,
    prompt_overlay: PromptOverlay | None | object = _DEFAULT_OVERLAY,
) -> Recipe:
    """The recipe for ``policies`` with the ParetoSaddler objective, gate and final selection.

    ``prepare_timeout_seconds`` is the timeout of the ``prepare`` session (the run's selection timeout).
    ``prompt_overlay`` defaults to the ParetoSaddler prompts; tests may pass another overlay or ``None``.
    """
    objective, gate, final = policies.objective, policies.gate, policies.final_selection
    if not isinstance(objective, ScoreAndCostObjective):
        raise ValueError("ParetoSaddler requires optimization.objective.type score_and_cost")
    if not isinstance(gate, ParetoScreenGate) or gate.objective != objective:
        raise ValueError("ParetoSaddler requires optimization.gate.type pareto_screen for the run's objective")
    if not isinstance(final, ParetoFinalSelection) or final.objective != objective:
        raise ValueError("ParetoSaddler requires optimization.final_selection.type pareto for the run's objective")
    pricing = objective.pricing
    screen_parameters = dict(gate.parameters)
    final_selection = final.mode
    overlay = ParetoPromptOverlay(pricing) if prompt_overlay is _DEFAULT_OVERLAY else prompt_overlay
    records = ParetoRecords(pricing)
    return Recipe(
        method=METHOD,
        start=(SeedDevelopmentEvaluation(), SeedArchive(pricing)),
        iteration=(
            ArchiveCurrent(),
            PolicyBatch(policies.task_selection),
            ArchivePreparation(),
            PricedMinibatchRun(pricing),
            FailureDrivenPatch(keep_recorded_candidate=True),
            QualityCostScreen(screen_parameters, pricing),
            DevelopmentOnPromotion(policies.development, pricing),
        ),
        state=(
            AcceptedPool(),
            ArchiveRecord(),
            Reflection(obligation_context=reflection_preparation, extra_context=reflection_session_preparation),
        ),
        final=ArchiveSelection(final_selection, pricing),
        parameters={
            "pricing": {
                "input_usd_per_million": pricing.input_usd_per_million,
                "cached_input_usd_per_million": pricing.cached_input_usd_per_million,
                "output_usd_per_million": pricing.output_usd_per_million,
            },
            "screen": {**_screen_defaults(), **screen_parameters},
            "final_selection": final_selection,
        },
        prompt_overlay=overlay,  # type: ignore[arg-type]
        # A benchmark with its own ParetoSaddler variant (Meta-ARE) renders the sessions from the method's
        # methodology and records; the prompt overlay applies to the others.
        method_support=records,
        # The research branch's records: Pareto statuses and the archive in snapshot.json and evolution_dag.json,
        # the working (current) candidate in IterationStarted, and an interrupted iteration resumed even when the
        # budget is spent.
        store_projection=records,
        iteration_started_details=_working_candidate,
        resume_started_iterations=True,
        session_timeouts={PREPARATION_KIND: prepare_timeout_seconds},
        session_kinds=(PREPARATION_KIND, "diagnose_patch", "reflect"),
        scenario_features=frozenset({"task_agent_usage"}),
    )


def _working_candidate(services: Services) -> dict[str, JsonValue]:
    """The archive's current member when the iteration starts: the iteration's working harness."""
    return {"working_candidate_id": latest_archive(services.store)["current_candidate_id"]}


def _screen_defaults() -> dict[str, JsonValue]:
    defaults = ParetoScreenParameters(repetitions=1)
    return {key: getattr(defaults, key) for key in SCREEN_KEYS}


def recipe_from_settings(
    policies: PolicyBundle, settings: Mapping[str, JsonValue], session_timeouts: Mapping[str, float]
) -> Recipe:
    """The registered method: ``method.settings`` has no keys; the ``prepare`` session uses the selection timeout."""
    # Checked at configuration time, before any paid work; the screen imports numpy only when it runs.
    if importlib.util.find_spec("numpy") is None:
        raise ValueError("method paretosaddler needs numpy; install AutoSaddler with the 'pareto' extra")
    if settings:
        raise ValueError(
            f"Invalid keys at method.settings for paretosaddler: extra={sorted(settings)}; pricing, the screen and "
            "the final selection are set by optimization.objective, optimization.gate and optimization.final_selection"
        )
    return paretosaddler_recipe(policies, prepare_timeout_seconds=session_timeouts["select"])
