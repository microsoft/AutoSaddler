"""ParetoSaddler's records and methodology for a benchmark that renders the method's sessions itself.

The research branch rendered ParetoSaddler's sessions in the Meta-ARE plugin, from a Pareto methodology that replaced
the shared one (``methodology/``: system invariants, diagnose/evolve/reflect methods, history-analysis and
causal-diagnosis skills). Here the method owns that methodology and the priced records, and hands both to the
benchmark's variant of its components (see ``ScenarioComponents.method_variant``) as a ``ParetoSupport``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

from autosaddler.v3.core.domain import Evaluation, JsonValue
from autosaddler.v3.core.events import RunEvent
from autosaddler.v3.core.run_state import RunState
from autosaddler.v3.methods.paretosaddler.components import ARCHIVE_NAMESPACE, archive_events
from autosaddler.v3.methods.paretosaddler.cost import Pricing, cost_record, observation_costs, observation_usage
from autosaddler.v3.methods.paretosaddler.screen import mean_cost, objective_runs
from autosaddler.v3.prompting.assets import PromptAsset, load_prompt_asset
from autosaddler.v3.prompting.pareto import ParetoHistory

METHODOLOGY_ROOT = Path(__file__).parent / "methodology"
# Provenance label of the methodology files (the research branch's were ``shared/pareto/...``).
METHODOLOGY_SOURCE_PREFIX = "methods/paretosaddler/methodology"


class ParetoRecords:
    """``ParetoSupport`` for ParetoSaddler: the archive and priced task-agent costs recorded by the run."""

    def __init__(self, pricing: Pricing) -> None:
        self.pricing = pricing

    def history(self, events: tuple[RunEvent, ...]) -> ParetoHistory | None:
        archives = archive_events(events)
        if not archives:
            return None
        archive = archives[-1].payload
        repetitions = cast(int, archive["repetitions"])
        by_id = {
            evaluation.evaluation_id: (operation, evaluation)
            for operation, evaluation in RunState.replay(events).evaluations.items()
        }
        development: dict[str, Mapping[str, JsonValue]] = {}
        for evaluation_id in cast(list[str], archive["evaluation_ids"]):
            operation, evaluation = by_id[evaluation_id]
            runs = objective_runs(evaluation, repetitions, observation_costs(events, operation, self.pricing))
            development[evaluation.candidate_id] = {
                "development_aggregate": evaluation.aggregate_score,
                "development_cost": mean_cost(runs),
                "development_evaluation_id": evaluation_id,
            }
        working: dict[int, str] = {}
        current: str | None = None
        for event in events:
            if event.event_type == "ExtensionStateChanged" and event.payload.get("namespace") == ARCHIVE_NAMESPACE:
                current = str(event.payload["current_candidate_id"])
            elif event.event_type == "IterationStarted" and current is not None:
                iteration = event.payload.get("iteration")
                if isinstance(iteration, int) and not isinstance(iteration, bool):
                    working[iteration] = current
        return ParetoHistory(
            repetitions=repetitions,
            archive_candidate_ids=tuple(cast(list[str], archive["archive_candidate_ids"])),
            current_candidate_id=str(archive["current_candidate_id"]),
            development=development,
            working_candidate_ids=working,
        )

    def observation_costs(
        self, events: tuple[RunEvent, ...], evaluation: Evaluation
    ) -> Mapping[tuple[str, int], JsonValue]:
        operation = next(
            (
                operation
                for operation, recorded in RunState.replay(events).evaluations.items()
                if recorded.evaluation_id == evaluation.evaluation_id
            ),
            None,
        )
        if operation is None:
            raise ValueError(f"Evaluation {evaluation.evaluation_id} is not recorded")
        usage = observation_usage(events, operation)
        return {
            (observation.case_id, observation.repetition): cost_record(
                usage.get((observation.case_id, observation.repetition), []), self.pricing
            )
            for observation in evaluation.observations
        }

    def methodology_asset(self, relative_path: str, asset_id: str) -> PromptAsset:
        return load_prompt_asset(
            root=METHODOLOGY_ROOT,
            relative_path=relative_path,
            asset_id=asset_id,
            source=f"{METHODOLOGY_SOURCE_PREFIX}/{relative_path}",
        )

    def methodology_sources(self) -> Mapping[str, str]:
        return {
            f"{METHODOLOGY_SOURCE_PREFIX}/{path.relative_to(METHODOLOGY_ROOT).as_posix()}": path.read_text(
                encoding="utf-8"
            )
            for path in sorted(METHODOLOGY_ROOT.rglob("*.md"))
        }
