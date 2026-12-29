"""What a quality-and-cost (Pareto) method gives a benchmark that renders the method's sessions itself.

ParetoSaddler's research branch rendered its sessions inside the Meta-ARE plugin: the plugin's prompt pack switched
to a Pareto methodology, its history bundle reported the archive and development costs, and its training evidence
reported each repetition's priced cost. In V3 the method prices usage and keeps the archive, so a benchmark that
adapts itself to the method (``ScenarioComponents.method_variant``) receives a ``ParetoSupport`` with those records.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from autosaddler.v3.core.domain import Evaluation, JsonValue
from autosaddler.v3.prompting.assets import PromptAsset


@dataclass(frozen=True, slots=True)
class ParetoHistory:
    """The Pareto fields of the optimization history, from the latest recorded archive.

    ``development`` maps every development-evaluated candidate of that archive to its ``development_aggregate``,
    ``development_cost`` and ``development_evaluation_id``; ``working_candidate_ids`` maps each started iteration to
    the archive's current member when it started.
    """

    repetitions: int
    archive_candidate_ids: tuple[str, ...]
    current_candidate_id: str
    development: Mapping[str, Mapping[str, JsonValue]]
    working_candidate_ids: Mapping[int, str] = field(default_factory=dict)


@runtime_checkable
class ParetoSupport(Protocol):
    """Records and prompt assets of a quality-and-cost method, for a benchmark's own variant of its components."""

    def history(self, events: tuple) -> ParetoHistory | None:
        """The Pareto history fields, or ``None`` before the first archive is recorded."""
        ...

    def observation_costs(self, events: tuple, evaluation: Evaluation) -> Mapping[tuple[str, int], JsonValue]:
        """Each observation's task-agent cost record, by (case_id, repetition)."""
        ...

    def methodology_asset(self, relative_path: str, asset_id: str) -> PromptAsset:
        """A file of the method's methodology (``prompts/``, ``skills/``, ``system/``) as a prompt asset."""
        ...

    def methodology_sources(self) -> Mapping[str, str]:
        """Every methodology file's text by its source label, for the run's prompt provenance."""
        ...
