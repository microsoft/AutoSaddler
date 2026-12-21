"""Session prompts for optimizing a Terminus-2 agent harness on Terminal-Bench 2.0.

The shared methodology (optimizer invariants, selection/diagnosis/reflection methods, history analysis, causal
diagnosis, verification baseline) is combined with this plugin's system context, task prompts and patch skills,
ported from the pre-V3 AutoSaddler Terminal-Bench 2 integration (its Terminal-Bench benchmark section and its
Terminal-Bench capability, steering and verification skills).

With the ``latest_node`` parent selection (V1's Session 0), the ``select`` session replaces ``evolve`` and every
session's system context gains the core latest-node selection overlay.

Patch phases (``patch_phase_mode``); the pre-V3 runs used ``full_coverage``:

* ``mixed``: every diagnosis session gets both the ``capability-patch`` and ``steering-patch`` skills.
* ``full_coverage``: the capability phase lasts until the iteration whose training batch completes coverage of the
  training set (or until ``capability_phase_max_iterations``, when positive); steering follows.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

from autosaddler.v3.core.domain import JsonValue, canonical_json, sha256_digest
from autosaddler.v3.plugins.terminal_bench_2.evidence import EVIDENCE_SCHEMA_VERSION
from autosaddler.v3.prompting.assets import (
    PromptComposition,
    ResolvedPromptAssets,
    load_prompt_asset,
    prompt_composition_record,
    resolve_prompt_composition,
)
from autosaddler.v3.prompting.history import build_history_bundle
from autosaddler.v3.prompting.models import SessionSpec
from autosaddler.v3.storage.local import LocalRunStore

_ASSET_ROOT = Path(__file__).parent
_PROMPTING_ROOT = Path(__file__).parents[2] / "prompting"
_SESSION_CONTEXT_PATH = ".autosaddler/session_context.json"
_TRAINING_EVIDENCE_PATH = ".autosaddler/training_evidence.json"
_PROMPT_ASSETS_PATH = ".autosaddler/prompt_assets.json"
_PHASE_SKILLS = {
    "mixed": ("capability-patch", "steering-patch"),
    "capability": ("capability-patch",),
    "steering": ("steering-patch",),
}


class TerminalBench2PromptPack:
    def __init__(
        self,
        *,
        store: LocalRunStore,
        project_subdir: PurePosixPath,
        writable_paths: Sequence[PurePosixPath],
        agent_import_paths: Sequence[str],
        terminus2_source: Path | None,
        python_executable: Path,
        train_case_ids: Sequence[str],
        patch_phase_mode: str,
        capability_phase_max_iterations: int,
    ) -> None:
        if patch_phase_mode not in ("mixed", "full_coverage"):
            raise ValueError(f"Unknown Terminal-Bench 2 patch_phase_mode: {patch_phase_mode}")
        if capability_phase_max_iterations < 0:
            raise ValueError("Terminal-Bench 2 capability_phase_max_iterations cannot be negative")
        self.store = store
        self.project_subdir = project_subdir
        self.writable_paths = tuple(writable_paths)
        self.agent_import_paths = tuple(agent_import_paths)
        self.terminus2_source = terminus2_source
        self.python_executable = python_executable
        self.train_case_ids = frozenset(train_case_ids)
        self.patch_phase_mode = patch_phase_mode
        self.capability_phase_max_iterations = capability_phase_max_iterations

    def patch_phase(self, iteration: int) -> str:
        if self.patch_phase_mode == "mixed":
            return "mixed"
        capability_end = self.capability_end_iteration(iteration)
        return "capability" if capability_end is None or iteration <= capability_end else "steering"

    def capability_end_iteration(self, through_iteration: int) -> int | None:
        """The first iteration whose batch completed coverage of the training set, or the configured fallback."""
        batches: dict[int, set[str]] = {}
        for event in self.store.events_of_type("BatchSampled"):
            number = event.payload.get("iteration")
            case_ids = event.payload.get("case_ids")
            if isinstance(number, int) and not isinstance(number, bool) and isinstance(case_ids, list):
                batches[number] = {str(case_id) for case_id in case_ids}
        observed: set[str] = set()
        for number in range(through_iteration + 1):
            observed |= batches.get(number, set())
            full = bool(self.train_case_ids) and self.train_case_ids <= observed
            forced = self.capability_phase_max_iterations > 0 and number >= self.capability_phase_max_iterations
            if (full and number in batches) or forced:
                return number
        return None

    def session(self, kind: str, context: Mapping[str, JsonValue]) -> SessionSpec:
        return self.composed_session(kind, context)[0]

    def composed_session(self, kind: str, context: Mapping[str, JsonValue]) -> tuple[SessionSpec, PromptComposition]:
        iteration = context.get("iteration")
        if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
            raise ValueError("Terminal-Bench 2 prompt context requires a nonnegative iteration")
        patch_phase = self.patch_phase(iteration)
        rendered_context: dict[str, JsonValue] = {
            **context,
            "patch_phase": patch_phase,
            "mutation_scope": {
                "project_dir": self.project_subdir.as_posix(),
                "writable_paths": [path.as_posix() for path in self.writable_paths],
                "agent_import_paths": list(self.agent_import_paths),
            },
            "runtime": {
                "python_executable": str(self.python_executable),
                "terminus2_source": str(self.terminus2_source) if self.terminus2_source is not None else None,
                "default_prompt_template": (
                    str(self.terminus2_source / "templates/terminus-json-plain.txt")
                    if self.terminus2_source is not None
                    else None
                ),
            },
        }
        workspace_files = {_SESSION_CONTEXT_PATH: canonical_json(rendered_context) + "\n"}
        workspace_files.update(build_history_bundle(self.store, context).workspace_files)

        if kind == "diagnose_patch":
            workspace_files[_TRAINING_EVIDENCE_PATH] = self._evidence(context.get("evidence"))
            schema = _diagnosis_schema()
            skill_paths: dict[str, str | None] = {"history-analysis": None, "diagnose": None}
            skill_paths.update({name: f"skills/{name}/SKILL.md" for name in _PHASE_SKILLS[patch_phase]})
            skill_paths["patch-verification"] = "skills/patch-verification/SKILL.md"
            mutation_label: str | None = patch_phase
        elif kind == "select":
            schema = _selection_schema(_strings(context.get("candidate_ids"), "candidate_ids"))
            skill_paths = {"history-analysis": None, "patch-verification": "skills/patch-verification/SKILL.md"}
            mutation_label = "selection"
        elif kind == "evolve":
            candidate_ids = _strings(context.get("candidate_ids"), "candidate_ids")
            options = _component_source_options(context.get("component_source_options"), candidate_ids)
            schema = _evolve_schema(candidate_ids, options)
            skill_paths = {"history-analysis": None}
            mutation_label = None
        elif kind == "reflect":
            schema = _reflection_schema()
            skill_paths = {"history-analysis": None}
            mutation_label = None
        else:
            raise ValueError(f"Unknown Terminal-Bench 2 session kind: {kind}")

        selection_mode = context.get("selection_mode", "accepted_pool")
        if selection_mode not in ("accepted_pool", "latest_node"):
            raise ValueError(f"Unknown Terminal-Bench 2 selection_mode: {selection_mode}")
        if (kind == "select") != (selection_mode == "latest_node") and kind in ("select", "evolve"):
            raise ValueError(f"Terminal-Bench 2 session kind {kind!r} does not match selection_mode {selection_mode!r}")
        composition = _composition(kind, patch_phase, skill_paths, latest_node=selection_mode == "latest_node")
        resolved = resolve_prompt_composition(composition)
        workspace_files[_PROMPT_ASSETS_PATH] = _provenance_manifest(resolved)
        spec = SessionSpec(
            kind=kind,
            system_context=resolved.system_context,
            task_prompt=resolved.task_prompt,
            skills=resolved.skills,
            output_schema=schema,
            workspace_files=workspace_files,
            capabilities=frozenset({"read_workspace", "edit_workspace", "run_commands", "load_skills"}),
            mutation_label=mutation_label,
        )
        return spec, composition

    def prompt_compositions(self) -> Mapping[str, PromptComposition]:
        return terminal_bench_2_prompt_compositions()

    def read_evidence(self, artifact: JsonValue | None) -> str:
        return self._evidence(artifact)

    def _evidence(self, raw_artifact: JsonValue | None) -> str:
        if not isinstance(raw_artifact, Mapping):
            raise TypeError("Terminal-Bench 2 diagnosis context requires an evidence artifact")
        uri = raw_artifact.get("uri")
        digest = raw_artifact.get("sha256")
        if not isinstance(uri, str) or not isinstance(digest, str):
            raise TypeError("Terminal-Bench 2 evidence artifact requires uri and sha256")
        payload = (self.store.run_dir / uri).read_bytes()
        if sha256_digest(payload) != digest:
            raise ValueError("Terminal-Bench 2 training evidence digest drift")
        value = json.loads(payload)
        if not isinstance(value, dict) or value.get("schema_version") != EVIDENCE_SCHEMA_VERSION:
            raise ValueError("Terminal-Bench 2 training evidence schema is invalid")
        return payload.decode("utf-8")


def _diagnosis_schema() -> Mapping[str, JsonValue]:
    return {
        "type": "object",
        "required": ["schema_version", "intent", "diagnosis", "expected_effect", "changed_paths"],
        "properties": {
            "schema_version": {"const": "autosaddler-terminal-bench-2-diagnosis/v1"},
            "intent": {"type": "string", "minLength": 1},
            "diagnosis": {"type": "string", "minLength": 1},
            "expected_effect": {"type": "string", "minLength": 1},
            "changed_paths": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "uniqueItems": True,
                "minItems": 1,
            },
        },
        "additionalProperties": False,
    }


def _evolve_schema(
    candidate_ids: tuple[str, ...],
    component_source_options: Mapping[str, tuple[str, ...]],
) -> Mapping[str, JsonValue]:
    return {
        "type": "object",
        "required": ["schema_version", "parent_ids", "component_sources", "rationale"],
        "properties": {
            "schema_version": {"const": "autosaddler-terminal-bench-2-evolution/v1"},
            "parent_ids": {
                "type": "array",
                "items": {"type": "string", "enum": list(candidate_ids)},
                "minItems": 1,
                "uniqueItems": True,
            },
            "component_sources": {
                "type": "object",
                "properties": {
                    path: {"type": "string", "enum": list(source_ids)}
                    for path, source_ids in component_source_options.items()
                },
                "additionalProperties": False,
            },
            "rationale": {"type": "string", "minLength": 1},
        },
        "additionalProperties": False,
    }


def _selection_schema(candidate_ids: tuple[str, ...]) -> Mapping[str, JsonValue]:
    return {
        "type": "object",
        "required": ["schema_version", "parent_candidate_ids", "reasoning"],
        "properties": {
            "schema_version": {"const": "autosaddler-terminal-bench-2-selection/v1"},
            "parent_candidate_ids": {
                "type": "array",
                "items": {"type": "string", "enum": list(candidate_ids)},
                "minItems": 1,
                "uniqueItems": True,
            },
            "reasoning": {"type": "string", "minLength": 1},
        },
        "additionalProperties": False,
    }


def _reflection_schema() -> Mapping[str, JsonValue]:
    return {
        "type": "object",
        "required": ["schema_version", "lessons"],
        "properties": {
            "schema_version": {"const": "autosaddler-terminal-bench-2-reflection/v1"},
            "lessons": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["scope", "statement", "evidence_case_ids"],
                    "properties": {
                        "scope": {"type": "string", "minLength": 1},
                        "statement": {"type": "string", "minLength": 1},
                        "evidence_case_ids": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
                    },
                    "additionalProperties": False,
                },
            },
        },
        "additionalProperties": False,
    }


def _component_source_options(value: JsonValue | None, candidate_ids: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("component_source_options must be an object")
    allowed = set(candidate_ids)
    options: dict[str, tuple[str, ...]] = {}
    for path, raw_source_ids in value.items():
        if not isinstance(path, str) or not path:
            raise TypeError("component_source_options keys must be non-empty strings")
        source_ids = _strings(raw_source_ids, f"component_source_options[{path!r}]")
        if any(source_id not in allowed for source_id in source_ids):
            raise ValueError(f"component_source_options[{path!r}] contains an unknown candidate")
        options[path] = source_ids
    return options


def _composition(
    kind: str,
    patch_phase: str,
    skill_paths: Mapping[str, str | None],
    *,
    latest_node: bool = False,
) -> PromptComposition:
    shared_skills = {
        "history-analysis": "methodology/skills/history-analysis/SKILL.md",
        "diagnose": "methodology/skills/causal-diagnosis/SKILL.md",
        "patch-verification": "methodology/skills/verification-baseline/SKILL.md",
    }
    task_assets = [
        _shared_asset(f"methodology/prompts/{_method_name(kind)}-method.md", f"methodology.prompt.{kind}"),
        _plugin_asset(f"prompts/{kind}.md", f"terminal_bench_2.prompt.{kind}"),
    ]
    if kind == "diagnose_patch":
        task_assets.append(
            _plugin_asset(f"prompts/phases/{patch_phase}.md", f"terminal_bench_2.prompt.phase.{patch_phase}")
        )
    return PromptComposition(
        system_assets=(
            _shared_asset("methodology/system/optimizer-invariants.md", "methodology.system.invariants"),
            *(
                (
                    _shared_asset(
                        "methodology/system/latest-node-selection.md",
                        "methodology.system.latest_node_selection",
                    ),
                )
                if latest_node
                else ()
            ),
            _plugin_asset("SYSTEM.md", "terminal_bench_2.system"),
        ),
        task_assets=tuple(task_assets),
        skill_assets={
            name: (
                *(
                    (_shared_asset(shared_skills[name], f"methodology.skill.{name}"),)
                    if name in shared_skills
                    else ()
                ),
                *((_plugin_asset(relative, f"terminal_bench_2.skill.{name}"),) if relative is not None else ()),
            )
            for name, relative in skill_paths.items()
        },
    )


def terminal_bench_2_prompt_compositions() -> dict[str, PromptComposition]:
    def diagnosis(phase: str) -> PromptComposition:
        skills: dict[str, str | None] = {"history-analysis": None, "diagnose": None}
        skills.update({name: f"skills/{name}/SKILL.md" for name in _PHASE_SKILLS[phase]})
        skills["patch-verification"] = "skills/patch-verification/SKILL.md"
        return _composition("diagnose_patch", phase, skills)

    def latest_node_diagnosis(phase: str) -> PromptComposition:
        skills: dict[str, str | None] = {"history-analysis": None, "diagnose": None}
        skills.update({name: f"skills/{name}/SKILL.md" for name in _PHASE_SKILLS[phase]})
        skills["patch-verification"] = "skills/patch-verification/SKILL.md"
        return _composition("diagnose_patch", phase, skills, latest_node=True)

    return {
        "evolve": _composition("evolve", "mixed", {"history-analysis": None}),
        "diagnose_patch.mixed": diagnosis("mixed"),
        "diagnose_patch.capability": diagnosis("capability"),
        "diagnose_patch.steering": diagnosis("steering"),
        "reflect": _composition("reflect", "mixed", {"history-analysis": None}),
        "latest_node.select": _composition(
            "select",
            "mixed",
            {"history-analysis": None, "patch-verification": "skills/patch-verification/SKILL.md"},
            latest_node=True,
        ),
        "latest_node.diagnose_patch.mixed": latest_node_diagnosis("mixed"),
        "latest_node.diagnose_patch.capability": latest_node_diagnosis("capability"),
        "latest_node.diagnose_patch.steering": latest_node_diagnosis("steering"),
        "latest_node.reflect": _composition("reflect", "mixed", {"history-analysis": None}, latest_node=True),
    }


def terminal_bench_2_prompt_composition_entity() -> Mapping[str, JsonValue]:
    return prompt_composition_record(
        plugin_name="terminal_bench_2",
        compositions={
            name: resolve_prompt_composition(composition)
            for name, composition in terminal_bench_2_prompt_compositions().items()
        },
    )


def _method_name(kind: str) -> str:
    return "diagnose" if kind == "diagnose_patch" else kind


def _shared_asset(relative_path: str, asset_id: str):
    return load_prompt_asset(
        root=_PROMPTING_ROOT,
        relative_path=relative_path,
        asset_id=asset_id,
        source=f"shared/{relative_path.removeprefix('methodology/')}",
    )


def _plugin_asset(relative_path: str, asset_id: str):
    return load_prompt_asset(
        root=_ASSET_ROOT,
        relative_path=relative_path,
        asset_id=asset_id,
        source=f"plugins/terminal_bench_2/{relative_path}",
    )


def _provenance_manifest(resolved: ResolvedPromptAssets) -> str:
    return (
        canonical_json(
            {
                "schema_version": "autosaddler-prompt-assets/v1",
                "assets": [
                    {
                        "asset_id": asset.asset_id,
                        "version": asset.version,
                        "source": asset.source,
                        "sha256": asset.sha256,
                        "bytes": asset.bytes,
                    }
                    for asset in resolved.provenance
                ],
                "resolved": {
                    "system_context_sha256": sha256_digest(resolved.system_context),
                    "task_prompt_sha256": sha256_digest(resolved.task_prompt),
                    "skill_sha256": {name: sha256_digest(content) for name, content in resolved.skills.items()},
                },
            }
        )
        + "\n"
    )


def _strings(value: JsonValue | None, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or any(not isinstance(item, str) for item in value):
        raise TypeError(f"Terminal-Bench 2 prompt context {label} must be a non-empty list of strings")
    return tuple(value)
