"""ParetoSaddler's records and methodology for a benchmark that renders the method's sessions itself.

The research branch rendered ParetoSaddler's sessions in the Meta-ARE plugin, from a Pareto methodology that replaced
the shared one (``methodology/``: system invariants, diagnose/evolve/reflect methods, history-analysis and
causal-diagnosis skills). Here the method owns that methodology and the priced records, and hands both to the
benchmark's variant of its components (see ``ScenarioComponents.method_variant``) as a ``ParetoSupport``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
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
    """``ParetoSupport`` for ParetoSaddler: the archive and priced task-agent costs recorded by the run. It is also
    the run store's ``ProjectionExtension``: the research branch's Pareto additions to ``snapshot.json`` and
    ``evolution_dag.json``."""

    def __init__(self, pricing: Pricing) -> None:
        self.pricing = pricing
        self._developments: dict[tuple[str, str, int], tuple[str, float, float]] = {}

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

    # --- projections (the research branch's ``LocalRunStore.refresh_projections``) ----------------------------

    def completed_operations(self, events: tuple[RunEvent, ...]) -> Iterable[str]:
        """The archive updates and screen decisions, which the research branch counted as completed operations."""
        return [event.operation_id for event in events if _is_pareto_event(event)]

    def snapshot(self, events: tuple[RunEvent, ...]) -> Mapping[str, JsonValue]:
        archives = archive_events(events)
        if not any(_is_pareto_event(event) for event in events):
            return {}
        latest = archives[-1].payload if archives else None
        return {
            "pareto": {
                "archive_candidate_ids": list(cast(list[str], latest["archive_candidate_ids"])) if latest else [],
                "current_candidate_id": cast(str, latest["current_candidate_id"]) if latest else None,
            }
        }

    def evolution_dag(
        self, events: tuple[RunEvent, ...], nodes: dict[str, dict[str, JsonValue]], selected: str | None
    ) -> Mapping[str, JsonValue]:
        """Screen decisions mark children ``promoted`` or ``declined``; each archive update gives its members'
        development score, cost and evaluation and marks them ``archived`` or ``dominated`` (as of the latest
        archive); the current member is ``current``. The selected candidate is marked after this."""
        if not any(_is_pareto_event(event) for event in events):
            return {}
        snapshot = cast(Mapping[str, JsonValue], self.snapshot(events)["pareto"])
        archive_ids = set(cast(list[str], snapshot["archive_candidate_ids"]))
        current = snapshot["current_candidate_id"]
        for event in events:  # the research branch set these statuses in event order
            candidate_id = event.payload.get("candidate_id")
            if not isinstance(candidate_id, str) or candidate_id not in nodes:
                continue
            if event.event_type == "EvolutionRecorded":
                nodes[candidate_id]["status"] = "accepted" if event.payload.get("accepted") else "declined"
            elif event.event_type == "AcceptanceDecided":
                verdict = cast(Mapping[str, JsonValue], event.payload["verdict"])
                nodes[candidate_id]["status"] = "promoted" if verdict["accepted"] else "declined"
        for archive in archive_events(events):
            repetitions = cast(int, archive.payload["repetitions"])
            for evaluation_id in cast(list[str], archive.payload["evaluation_ids"]):
                candidate_id, score, cost = self._development(events, evaluation_id, repetitions)
                node = nodes[candidate_id]
                node["development_aggregate"] = score
                node["development_cost"] = cost
                node["development_evaluation_id"] = evaluation_id
                node["status"] = "archived" if candidate_id in archive_ids else "dominated"
        if isinstance(current, str):
            nodes[current]["status"] = "current"
        return {
            "archive_candidate_ids": snapshot["archive_candidate_ids"],
            "current_candidate_id": current,
            "selected_candidate_id": selected,
        }

    def _development(
        self, events: tuple[RunEvent, ...], evaluation_id: str, repetitions: int
    ) -> tuple[str, float, float]:
        """A completed development evaluation's candidate, score and mean priced cost. Projections are refreshed
        after every event, so these are cached: a completed evaluation and its usage records never change."""
        key = (events[0].run_id, evaluation_id, repetitions)
        if key not in self._developments:
            for operation, evaluation in RunState.replay(events).evaluations.items():
                if evaluation.evaluation_id == evaluation_id:
                    score = evaluation.aggregate_score
                    assert score is not None
                    runs = objective_runs(evaluation, repetitions, observation_costs(events, operation, self.pricing))
                    self._developments[key] = (evaluation.candidate_id, score, mean_cost(runs))
                    break
            else:
                raise ValueError(f"Archived evaluation {evaluation_id} is not recorded")
        return self._developments[key]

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


def _is_pareto_event(event: RunEvent) -> bool:
    """An archive update or a screen decision (every gate decision of a ParetoSaddler run is the screen's)."""
    return event.event_type == "AcceptanceDecided" or (
        event.event_type == "ExtensionStateChanged" and event.payload.get("namespace") == ARCHIVE_NAMESPACE
    )
