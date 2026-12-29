"""What ActiveSaddler's failure-pattern curriculum gives a benchmark that adapts itself to the method.

ActiveSaddler adds three sessions to every benchmark: ``extract_patterns``, ``decide_arm`` and ``score_arms``. Each
ends with a response contract (a prompt asset) and has an output schema version. On a benchmark without a variant
for the method, the method's prompt overlay renders them with generic contracts. A benchmark with contracts of its
own (Meta-ARE, as in the research branch) supplies them through its variant for the method
(``ScenarioComponents.method_variant``): it receives a ``CurriculumSupport`` and builds its prompt pack and the
curriculum provenance with its contracts, so the plugin does not import method code.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from autosaddler.v3.core.domain import JsonValue
from autosaddler.v3.prompting.assets import PromptAsset

if TYPE_CHECKING:
    from autosaddler.v3.core.ports import PromptPack
    from autosaddler.v3.storage.local import LocalRunStore


@dataclass(frozen=True, slots=True)
class CurriculumContract:
    """A benchmark's response contract for one curriculum session: the contract prompt and the output schema version."""

    asset: PromptAsset
    schema_version: str

    def __post_init__(self) -> None:
        if not self.schema_version:
            raise ValueError("Curriculum contracts require a schema version")


@runtime_checkable
class CurriculumSupport(Protocol):
    """The curriculum's prompts, for a benchmark's own variant of its components."""

    def prompt_pack(
        self, base: "PromptPack", store: "LocalRunStore", contracts: Mapping[str, CurriculumContract]
    ) -> "PromptPack":
        """``base`` with the curriculum's sessions and prompts, using the benchmark's contracts by session kind."""
        ...

    def provenance(
        self, base: "PromptPack", *, plugin_name: str, contracts: Mapping[str, CurriculumContract]
    ) -> Mapping[str, str | Mapping[str, JsonValue]]:
        """The curriculum's prompt sources and compositions on ``base``, to record with the run."""
        ...
