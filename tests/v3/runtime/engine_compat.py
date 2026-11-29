"""Builds the V3 orchestrator with the AutoSaddler recipe from V2-engine-style arguments.

Lets the ported V2 engine tests run against V3 with minimal edits. Uses V3's default step order.
"""

from __future__ import annotations

from autosaddler.v3.methods.autosaddler import autosaddler_recipe
from autosaddler.v3.orchestrator import Orchestrator


def AutoSaddlerOrchestrator(  # noqa: N802 - stands in for the V2 engine class in ported tests
    *,
    store,
    scenario,
    provider,
    policies,
    diagnosis_patch_timeout_seconds: float = 30.0,
    selection_timeout_seconds: float | None = None,
    reflection_timeout_seconds: float | None = None,
    session_retries: int = 2,
    session_retry_backoff_seconds: float = 0.0,
    step_order: str = "harness_first",
) -> Orchestrator:
    orchestrator = Orchestrator(
        store=store,
        scenario=scenario,
        provider=provider,
        recipe=autosaddler_recipe(policies, step_order=step_order),
        budget=policies.budget,
        session_timeouts={
            "evolve": selection_timeout_seconds or diagnosis_patch_timeout_seconds,
            "diagnose_patch": diagnosis_patch_timeout_seconds,
            "reflect": reflection_timeout_seconds or diagnosis_patch_timeout_seconds,
        },
        session_retries=session_retries,
        session_retry_backoff_seconds=session_retry_backoff_seconds,
    )
    orchestrator.policies = policies  # ported tests reuse the policies when they resume
    return orchestrator
