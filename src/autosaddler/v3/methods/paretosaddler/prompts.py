"""ParetoSaddler's additions to a benchmark's prompts.

The research branch replaced the shared methodology with Pareto variants. Here the method appends its guidance to
the benchmark's own prompts instead, so benchmark prompts and non-Pareto runs stay unchanged (I-09, I-10):

* ``prepare`` is built from the benchmark's ``evolve`` session: the benchmark's workspace, history and output
  contract, with the preparation task and two more output fields (``changed_paths``, ``donor_candidate_ids``).
* ``diagnose_patch`` and ``reflect`` get the Pareto guidance appended.
* Every session gets ``.autosaddler/pareto/archive.json`` (development score and cost of each archive member) and
  ``.autosaddler/pareto/prompt_overlay.json`` (digests of the added assets); diagnosis also gets
  ``.autosaddler/pareto/training_costs.json``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from importlib import resources

from autosaddler.v3.core.domain import JsonValue, canonical_json, sha256_digest
from autosaddler.v3.core.events import operation_id
from autosaddler.v3.core.ports import PromptPack
from autosaddler.v3.methods.paretosaddler.components import PREPARATION_KIND, archive_events, archive_members
from autosaddler.v3.methods.paretosaddler.cost import Pricing, observation_costs
from autosaddler.v3.prompting.models import SessionKind, SessionSpec
from autosaddler.v3.storage.local import LocalRunStore

OVERLAY_SCHEMA_VERSION = "autosaddler-pareto-prompt-overlay/v1"
_ASSETS = {
    "system": "prompts/system.md",
    PREPARATION_KIND: "prompts/prepare.md",
    "diagnose_patch": "prompts/diagnose.md",
    "reflect": "prompts/reflect.md",
}


def _asset(relative: str) -> str:
    return resources.files("autosaddler.v3.methods.paretosaddler").joinpath(relative).read_text(encoding="utf-8")


class ParetoPromptOverlay:
    name = "paretosaddler"

    def __init__(self, pricing: Pricing) -> None:
        self.pricing = pricing

    def wrap(self, prompt_pack: PromptPack, store: LocalRunStore) -> PromptPack:
        return _ParetoPromptPack(prompt_pack, store, self.pricing)


class _ParetoPromptPack:
    def __init__(self, base: PromptPack, store: LocalRunStore, pricing: Pricing) -> None:
        self.base = base
        self.store = store
        self.pricing = pricing

    def session(self, kind: SessionKind, context: Mapping[str, JsonValue]) -> SessionSpec:
        if kind == PREPARATION_KIND:
            spec = _preparation(self.base.session("evolve", context))
        else:
            spec = self.base.session(kind, context)
            if kind in _ASSETS:
                spec = dataclasses.replace(spec, task_prompt=f"{spec.task_prompt}\n\n{_asset(_ASSETS[kind])}")
        used = ["system", *([kind] if kind in _ASSETS else [])]
        files = dict(spec.workspace_files)
        files[".autosaddler/pareto/archive.json"] = self._archive()
        if kind == "diagnose_patch" and isinstance(context.get("iteration"), int):
            files[".autosaddler/pareto/training_costs.json"] = self._training_costs(int(context["iteration"]))
        files[".autosaddler/pareto/prompt_overlay.json"] = (
            canonical_json(
                {
                    "schema_version": OVERLAY_SCHEMA_VERSION,
                    "assets": [
                        {"path": _ASSETS[name], "sha256": sha256_digest(_asset(_ASSETS[name]))} for name in used
                    ],
                }
            )
            + "\n"
        )
        return dataclasses.replace(
            spec,
            system_context=f"{spec.system_context}\n\n{_asset(_ASSETS['system'])}",
            workspace_files=files,
        )

    def _archive(self) -> str:
        if not archive_events(self.store.events()):
            return canonical_json({"members": []}) + "\n"
        return canonical_json({"members": archive_members(self.store, self.pricing)}) + "\n"

    def _training_costs(self, iteration: int) -> str:
        operation = operation_id(self.store.run_id, "iteration", iteration, "train-before")
        costs = observation_costs(self.store.events(), operation, self.pricing)
        return (
            canonical_json(
                {
                    "unit": "USD",
                    "observations": [
                        {"case_id": case_id, "repetition": repetition, "task_agent_cost": cost}
                        for (case_id, repetition), cost in sorted(costs.items())
                    ],
                }
            )
            + "\n"
        )


def _preparation(evolve: SessionSpec) -> SessionSpec:
    schema = dict(evolve.output_schema)
    properties = dict(schema.get("properties", {}))  # type: ignore[arg-type]
    properties["changed_paths"] = {"type": "array", "items": {"type": "string"}, "uniqueItems": True}
    properties["donor_candidate_ids"] = {"type": "array", "items": {"type": "string"}, "uniqueItems": True}
    required = list(schema.get("required", []))  # type: ignore[arg-type]
    required += [key for key in ("changed_paths", "donor_candidate_ids") if key not in required]
    return dataclasses.replace(
        evolve,
        kind=PREPARATION_KIND,
        task_prompt=_asset(_ASSETS[PREPARATION_KIND]),
        output_schema={**schema, "properties": properties, "required": required},
        mutation_label="preparation",
    )
