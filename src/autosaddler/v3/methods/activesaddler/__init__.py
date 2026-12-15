"""ActiveSaddler as a V3 recipe: AutoSaddler whose training tasks come from an agent-driven failure-pattern curriculum.

Each iteration chooses the working harness first (``AgentParentSelection``), then the curriculum chooses the batch
(``CurriculumBatch``): it draws unseen training cases, or pulls a failure-pattern arm, after a ``decide_arm`` session
and, for a pull, a ``score_arms`` session. After each reflection, an ``extract_patterns`` session groups the
iteration's failures into patterns (``CurriculumUpdates``). The curriculum prompts are added to the benchmark's
prompt pack by a prompt overlay (``CurriculumPromptOverlay``).

Intentional changes from the research branch (``feat/activesaddler``), each switchable for the regression tests:

* ``failure_rule``: a case failed if any of its repetitions did not succeed (``any_unsuccessful``), not if its mean
  score is below 0.5 (``mean_score_below_half``, the research branch);
* ``reflection_context``: the reflection session also gets the curriculum overlay and a compact view of how the
  batch was chosen (the arm decision and the pulled pattern). The research branch's reflection did not.
"""

from __future__ import annotations

from collections.abc import Mapping

from autosaddler.v3.components.shared import (
    AcceptedPool,
    AgentParentSelection,
    BestOnDevelopment,
    DevelopmentOnAccept,
    FailureDrivenPatch,
    MinibatchRun,
    Reflection,
    SeedDevelopmentEvaluation,
    StrictImprovementGate,
)
from autosaddler.v3.core.domain import JsonValue
from autosaddler.v3.core.policies import EpochShuffledTaskSelectionPolicy, PolicyBundle
from autosaddler.v3.methods.activesaddler.components import ActiveSaddlerHooks, CurriculumBatch, CurriculumUpdates
from autosaddler.v3.methods.activesaddler.curriculum import FAILURE_RULES, curriculum_from_settings
from autosaddler.v3.methods.activesaddler.prompts import CurriculumPromptOverlay, prompt_source_entities
from autosaddler.v3.orchestrator.recipe import PromptOverlay, Recipe

METHOD = "activesaddler"

__all__ = ["FAILURE_RULES", "METHOD", "activesaddler_recipe"]


def activesaddler_recipe(
    policies: PolicyBundle,
    *,
    settings: Mapping[str, JsonValue],
    failure_rule: str = "any_unsuccessful",
    reflection_context: bool = True,
    prompt_overlay: PromptOverlay | None = None,
) -> Recipe:
    """Build the recipe; batch size and seed come from the epoch-shuffled task selection in ``policies``.

    ``prompt_overlay`` replaces the curriculum prompt overlay (the regression tests use a fake scenario whose prompt
    pack renders the curriculum sessions itself).
    """
    task_selection = policies.task_selection
    if type(task_selection) is not EpochShuffledTaskSelectionPolicy:
        raise ValueError("ActiveSaddler requires optimization.task_selection.type epoch_shuffled")
    curriculum = curriculum_from_settings(
        batch_size=task_selection.batch_size,
        seed=task_selection.seed,
        settings=settings,
        failure_rule=failure_rule,
    )
    hooks = ActiveSaddlerHooks(curriculum, reflection_context=reflection_context)
    overlay = prompt_overlay if prompt_overlay is not None else CurriculumPromptOverlay(failure_rule=failure_rule)
    return Recipe(
        method=METHOD,
        start=(SeedDevelopmentEvaluation(),),
        iteration=(
            AgentParentSelection(extra_context=hooks.evolve_context),
            CurriculumBatch(curriculum),
            MinibatchRun(),
            FailureDrivenPatch(extra_context=hooks.diagnosis_context),
            StrictImprovementGate(policies.gate),
            DevelopmentOnAccept(policies.development),
        ),
        # Reflection is declared before the curriculum, so a reflection runs before the extraction it schedules.
        state=(
            AcceptedPool(),
            Reflection(
                obligation_context=hooks.reflection_obligation,
                extra_context=hooks.reflection_session,
                after_lessons=hooks.after_lessons,
            ),
            CurriculumUpdates(curriculum),
        ),
        final=BestOnDevelopment(policies.final_selection),
        parameters={
            "settings": curriculum.settings_record(),
            "batch_size": curriculum.batch_size,
            "seed": curriculum.seed,
            "failure_rule": failure_rule,
            "reflection_context": reflection_context,
        },
        session_timeouts=curriculum.session_timeouts(),
        prompt_overlay=overlay,
        resolved_entities=prompt_source_entities() if prompt_overlay is None else {},
    )
