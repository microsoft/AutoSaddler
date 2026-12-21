"""What a benchmark's prompt pack may offer a method that extends its sessions.

A method extends a benchmark's sessions with its own prompts, either through its prompt overlay
(``orchestrator.recipe.PromptOverlay``) or, for a benchmark with its own variant for the method
(``ScenarioComponents.method_variant``), through that variant. The interface here is optional and method-neutral,
so a plugin can take part without importing method code:

* ``ComposablePromptPack``: the pack reports which prompt assets it composed a session from, so a method can extend
  the composition itself (rather than appending text) and the session's ``.autosaddler/prompt_assets.json`` lists
  every asset the session receives. It also reads training evidence in the benchmark's own format.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from autosaddler.v3.core.domain import JsonValue
from autosaddler.v3.prompting.assets import PromptComposition
from autosaddler.v3.prompting.models import SessionSpec

# Where every plugin's prompt pack lists the assets a session was composed from.
PROMPT_ASSETS_PATH = ".autosaddler/prompt_assets.json"


@runtime_checkable
class ComposablePromptPack(Protocol):
    def composed_session(
        self, kind: str, context: Mapping[str, JsonValue]
    ) -> tuple[SessionSpec, PromptComposition]:
        """The session and the composition its system context, task prompt and skills were resolved from."""
        ...

    def prompt_compositions(self) -> Mapping[str, PromptComposition]:
        """The compositions recorded in ``resolved/prompts/compositions.json``, by name."""
        ...

    def read_evidence(self, artifact: JsonValue | None) -> str:
        """A training evidence artifact's text, checked against its digest and the benchmark's evidence schema."""
        ...
