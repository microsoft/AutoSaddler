from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

from autosaddler.v3.core.domain import JsonValue, canonical_json, sha256_digest
from autosaddler.v3.prompting.assets import (
    PromptComposition,
    ResolvedPromptAssets,
    load_prompt_asset,
    prompt_composition_record,
    resolve_prompt_composition,
)
from autosaddler.v3.prompting.curriculum import CurriculumContract
from autosaddler.v3.prompting.history import build_history_bundle
from autosaddler.v3.prompting.models import SessionSpec
from autosaddler.v3.prompting.pareto import ParetoSupport
from autosaddler.v3.storage.local import LocalRunStore

_ASSET_ROOT = Path(__file__).parent
_PROMPTING_ROOT = Path(__file__).parents[2] / "prompting"
_SESSION_CONTEXT_PATH = ".autosaddler/session_context.json"
_TRAINING_EVIDENCE_PATH = ".autosaddler/training_evidence.json"
_PROMPT_ASSETS_PATH = ".autosaddler/prompt_assets.json"
# Meta-ARE's own response contracts for ActiveSaddler's curriculum sessions (as in the research branch): the
# contract prompt under curriculum/prompts/ and the output schema version.
_CURRICULUM_SCHEMA_VERSIONS = {
    "extract_patterns": "autosaddler-meta-are-pattern-extraction/v1",
    "decide_arm": "autosaddler-meta-are-arm-decision/v1",
    "score_arms": "autosaddler-meta-are-arm-scoring/v1",
}
# ParetoSaddler's preparation session kind (the research branch rendered it as its Pareto ``evolve`` session).
PREPARATION_KIND = "prepare"


class MetaAREPromptPack:
    def __init__(
        self,
        *,
        store: LocalRunStore,
        writable_paths: Sequence[PurePosixPath],
        capability_phase_iterations: int,
        capability_transition_mode: str = "iterations",
        capability_phase_max_iterations: int = 0,
        train_case_ids: Sequence[str] = (),
        pareto: ParetoSupport | None = None,
    ) -> None:
        """With ``pareto`` (the variant for ParetoSaddler), sessions are rendered as the research branch rendered
        them once the run has a Pareto archive: the method's Pareto methodology replaces the shared one, the
        Meta-ARE Pareto prompts (``pareto/prompts/``) are added, the history has the archive and costs, and the
        ``prepare`` session prepares the fixed current candidate within the patch phase's scope and skills.
        """
        if not writable_paths:
            raise ValueError("Meta-ARE prompt pack requires writable paths")
        if capability_phase_iterations < 0:
            raise ValueError("Meta-ARE capability phase iterations cannot be negative")
        if capability_phase_max_iterations < 0:
            raise ValueError("Meta-ARE capability phase max iterations cannot be negative")
        if capability_transition_mode not in {"iterations", "full_coverage"}:
            raise ValueError(f"Unknown Meta-ARE capability transition mode: {capability_transition_mode}")
        if capability_transition_mode == "full_coverage" and not train_case_ids:
            raise ValueError("Meta-ARE full_coverage transitions require training case IDs")
        self.store = store
        self.writable_paths = tuple(writable_paths)
        self.capability_phase_iterations = capability_phase_iterations
        self.capability_transition_mode = capability_transition_mode
        self.capability_phase_max_iterations = capability_phase_max_iterations
        self.train_case_ids = frozenset(train_case_ids)
        self.pareto = pareto

    def session(self, kind: str, context: Mapping[str, JsonValue]) -> SessionSpec:
        return self.composed_session(kind, context)[0]

    def composed_session(self, kind: str, context: Mapping[str, JsonValue]) -> tuple[SessionSpec, PromptComposition]:
        iteration = context.get("iteration")
        if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
            raise ValueError("Meta-ARE prompt context requires a nonnegative iteration")
        patch_phase = self.patch_phase(iteration)
        pareto_history = self.pareto.history(self.store.events()) if self.pareto is not None else None
        # The research branch rendered every session with an objective mode once its prompt pack knew the method.
        objective_mode = None if self.pareto is None else "pareto" if pareto_history is not None else "accuracy"
        rendered_context: dict[str, JsonValue] = {
            **context,
            **({"objective_mode": objective_mode} if objective_mode is not None else {}),
            "patch_phase": patch_phase,
            "mutation_scope": [path.as_posix() for path in self.writable_paths],
        }
        workspace_files = {
            _SESSION_CONTEXT_PATH: canonical_json(rendered_context) + "\n",
        }
        workspace_files.update(build_history_bundle(self.store, context, pareto=pareto_history).workspace_files)

        if kind == "diagnose_patch":
            workspace_files[_TRAINING_EVIDENCE_PATH] = self._evidence(context.get("evidence"))
            schema = _diagnosis_schema()
            skill_paths = {
                "history-analysis": None,
                "diagnose": None,
                f"{patch_phase}-patch": f"skills/{patch_phase}-patch/SKILL.md",
                "patch-verification": "skills/patch-verification/SKILL.md",
            }
            mutation_label = patch_phase
        elif kind in {"evolve", PREPARATION_KIND} and objective_mode == "pareto":
            # Preparation of the fixed current candidate (the research branch's Pareto ``evolve`` session).
            candidate_ids = _strings(context.get("candidate_ids"), "candidate_ids")
            base_id = context.get("fixed_current_candidate_id")
            if candidate_ids != (base_id,):
                raise ValueError("Pareto preparation must receive only the recorded current as its base")
            donors = _optional_strings(context.get("donor_candidate_ids"), "donor_candidate_ids")
            schema = _pareto_evolve_schema(candidate_ids[0], donors)
            skill_paths = {
                "history-analysis": None,
                f"{patch_phase}-patch": f"skills/{patch_phase}-patch/SKILL.md",
                "patch-verification": "skills/patch-verification/SKILL.md",
            }
            # The patch phase, so verification rejects Python edits in the steering phase.
            mutation_label = patch_phase
        elif kind == "evolve":
            candidate_ids = _strings(context.get("candidate_ids"), "candidate_ids")
            component_source_options = _component_source_options(
                context.get("component_source_options"),
                candidate_ids,
            )
            schema = _evolve_schema(candidate_ids, component_source_options)
            skill_paths = {"history-analysis": None}
            mutation_label = None
        elif kind == "reflect":
            schema = _reflection_schema()
            skill_paths = {"history-analysis": None}
            mutation_label = None
        else:
            raise ValueError(f"Unknown Meta-ARE session kind: {kind}")

        composition = _composition(
            "evolve" if kind == PREPARATION_KIND else kind,
            skill_paths,
            objective_mode=objective_mode or "accuracy",
            pareto=self.pareto,
        )
        resolved = resolve_prompt_composition(composition)
        workspace_files[_PROMPT_ASSETS_PATH] = _provenance_manifest(resolved, objective_mode=objective_mode)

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
        return meta_are_prompt_compositions()

    def read_evidence(self, artifact: JsonValue | None) -> str:
        return self._evidence(artifact)

    def patch_phase(self, iteration: int) -> str:
        """Return the patch phase; full_coverage switches after every training case was sampled once."""
        if self.capability_transition_mode == "iterations":
            return "capability" if iteration + 1 <= self.capability_phase_iterations else "steering"
        if self.capability_phase_max_iterations and iteration >= self.capability_phase_max_iterations:
            return "steering"
        covered: set[str] = set()
        for event in self.store.events_of_type("BatchSampled"):
            sampled_iteration = event.payload.get("iteration")
            case_ids = event.payload.get("case_ids")
            if not isinstance(sampled_iteration, int) or not isinstance(case_ids, list):
                raise TypeError("BatchSampled events require an iteration and case IDs")
            if sampled_iteration >= iteration:
                continue
            covered.update(str(case_id) for case_id in case_ids)
            if self.train_case_ids <= covered:
                return "steering"
        return "capability"

    def _evidence(self, raw_artifact: JsonValue | None) -> str:
        if not isinstance(raw_artifact, Mapping):
            raise TypeError("Meta-ARE diagnosis context requires an evidence artifact")
        uri = raw_artifact.get("uri")
        digest = raw_artifact.get("sha256")
        if not isinstance(uri, str) or not isinstance(digest, str):
            raise TypeError("Meta-ARE evidence artifact requires uri and sha256")
        path = self.store.run_dir / uri
        payload = path.read_bytes()
        if sha256_digest(payload) != digest:
            raise ValueError("Meta-ARE training evidence digest drift")
        value = json.loads(payload)
        if not isinstance(value, dict) or value.get("schema_version") != "autosaddler-meta-are-evidence/v1":
            raise ValueError("Meta-ARE training evidence schema is invalid")
        return payload.decode("utf-8")


def _diagnosis_schema() -> Mapping[str, JsonValue]:
    required = ["schema_version", "intent", "diagnosis", "expected_effect", "changed_paths"]
    return {
        "type": "object",
        "required": required,
        "properties": {
            "schema_version": {"const": "autosaddler-meta-are-diagnosis/v1"},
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
    required = ["schema_version", "parent_ids", "component_sources", "rationale"]
    return {
        "type": "object",
        "required": required,
        "properties": {
            "schema_version": {"const": "autosaddler-meta-are-evolution/v1"},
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


def _pareto_evolve_schema(base_id: str, donors: tuple[str, ...]) -> Mapping[str, JsonValue]:
    """The preparation output: the fixed current as the only parent, the changed paths and the eligible donors used."""
    schema = dict(_evolve_schema((base_id,), {}))
    properties = dict(schema["properties"])  # type: ignore[arg-type]
    properties["parent_ids"] = {**properties["parent_ids"], "maxItems": 1}  # type: ignore[dict-item]
    properties["changed_paths"] = {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "uniqueItems": True,
    }
    properties["donor_candidate_ids"] = {
        "type": "array",
        "uniqueItems": True,
        **({"items": {"type": "string", "enum": list(donors)}} if donors else {"maxItems": 0}),
    }
    schema["properties"] = properties
    schema["required"] = [*schema["required"], "changed_paths", "donor_candidate_ids"]  # type: ignore[misc]
    return schema


def _component_source_options(
    value: JsonValue | None,
    candidate_ids: tuple[str, ...],
) -> dict[str, tuple[str, ...]]:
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


def _reflection_schema() -> Mapping[str, JsonValue]:
    return {
        "type": "object",
        "required": ["schema_version", "lessons"],
        "properties": {
            "schema_version": {"const": "autosaddler-meta-are-reflection/v1"},
            "lessons": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["scope", "statement", "evidence_case_ids"],
                    "properties": {
                        "scope": {"type": "string", "minLength": 1},
                        "statement": {"type": "string", "minLength": 1},
                        "evidence_case_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "uniqueItems": True,
                        },
                    },
                    "additionalProperties": False,
                },
            },
        },
        "additionalProperties": False,
    }


def _composition(
    kind: str,
    skill_paths: Mapping[str, str | None],
    *,
    objective_mode: str = "accuracy",
    pareto: ParetoSupport | None = None,
) -> PromptComposition:
    """The session's prompt composition. In the Pareto mode (as in the research branch) the method's Pareto
    methodology replaces the shared system invariants, method prompt, history-analysis and causal-diagnosis skills;
    the Meta-ARE Pareto prompt follows the plugin prompt, which the preparation session does not use."""
    if objective_mode == "pareto":
        assert pareto is not None
        methodology_asset = pareto.methodology_asset
        methodology_id = "methodology.pareto"
    else:
        methodology_asset = _methodology_asset
        methodology_id = "methodology"
    shared_skills = {
        "history-analysis": "skills/history-analysis/SKILL.md",
        "diagnose": "skills/causal-diagnosis/SKILL.md",
    }
    return PromptComposition(
        system_assets=(
            methodology_asset("system/optimizer-invariants.md", f"{methodology_id}.system.invariants"),
            _plugin_asset("SYSTEM.md", "meta_are.system"),
        ),
        task_assets=(
            methodology_asset(f"prompts/{_method_name(kind)}-method.md", f"{methodology_id}.prompt.{kind}"),
            *(
                ()
                if objective_mode == "pareto" and kind == "evolve"
                else (_plugin_asset(f"prompts/{kind}.md", f"meta_are.prompt.{kind}"),)
            ),
            *(
                (_plugin_asset(f"pareto/prompts/{kind}.md", f"meta_are.pareto.prompt.{kind}"),)
                if objective_mode == "pareto"
                else ()
            ),
        ),
        skill_assets={
            name: (
                *(
                    (methodology_asset(shared_skills[name], f"{methodology_id}.skill.{name}"),)
                    if name in shared_skills
                    else ()
                ),
                *(
                    (
                        _shared_asset(
                            "methodology/skills/verification-baseline/SKILL.md", "methodology.skill.patch-verification"
                        ),
                    )
                    if name == "patch-verification"
                    else ()
                ),
                *(
                    (_plugin_asset(relative_path, f"meta_are.skill.{name}"),)
                    if relative_path is not None
                    else ()
                ),
            )
            for name, relative_path in skill_paths.items()
        },
    )


def curriculum_contracts() -> dict[str, CurriculumContract]:
    """Meta-ARE's contracts for ActiveSaddler's curriculum sessions, by session kind (used by its variant)."""
    return {
        kind: CurriculumContract(
            asset=_plugin_asset(f"curriculum/prompts/{kind}.md", f"meta_are.prompt.{kind}"),
            schema_version=schema_version,
        )
        for kind, schema_version in _CURRICULUM_SCHEMA_VERSIONS.items()
    }


_SKILLS: Mapping[str, Mapping[str, str | None]] = {
    "evolve": {"history-analysis": None},
    "diagnose_patch.capability": {
        "history-analysis": None,
        "diagnose": None,
        "capability-patch": "skills/capability-patch/SKILL.md",
        "patch-verification": "skills/patch-verification/SKILL.md",
    },
    "diagnose_patch.steering": {
        "history-analysis": None,
        "diagnose": None,
        "steering-patch": "skills/steering-patch/SKILL.md",
        "patch-verification": "skills/patch-verification/SKILL.md",
    },
    "reflect": {"history-analysis": None},
}


def meta_are_prompt_compositions() -> dict[str, PromptComposition]:
    """The plugin's session compositions by name (``ComposablePromptPack.prompt_compositions``)."""
    return {name: _composition(name.split(".")[0], paths) for name, paths in _SKILLS.items()}


def meta_are_prompt_composition_entity(pareto: ParetoSupport | None = None) -> Mapping[str, JsonValue]:
    """The run's prompt compositions; with ``pareto`` also the ``pareto.*`` compositions (as the research branch
    recorded them, where ``pareto.evolve.<phase>`` is the preparation session)."""
    compositions = dict(meta_are_prompt_compositions())
    if pareto is not None:
        pareto_skills = {
            **{name: paths for name, paths in _SKILLS.items() if name != "evolve"},
            **{
                f"evolve.{phase}": {
                    "history-analysis": None,
                    f"{phase}-patch": f"skills/{phase}-patch/SKILL.md",
                    "patch-verification": "skills/patch-verification/SKILL.md",
                }
                for phase in ("capability", "steering")
            },
        }
        compositions.update(
            {
                f"pareto.{name}": _composition(name.split(".")[0], paths, objective_mode="pareto", pareto=pareto)
                for name, paths in pareto_skills.items()
            }
        )
    return prompt_composition_record(
        plugin_name="meta_are",
        compositions={name: resolve_prompt_composition(composition) for name, composition in compositions.items()},
    )


def _method_name(kind: str) -> str:
    return "diagnose" if kind == "diagnose_patch" else kind


def _methodology_asset(relative_path: str, asset_id: str):
    return _shared_asset(f"methodology/{relative_path}", asset_id)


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
        source=f"plugins/meta_are/{relative_path}",
    )


def _provenance_manifest(resolved: ResolvedPromptAssets, *, objective_mode: str | None = None) -> str:
    return (
        canonical_json(
            {
                "schema_version": "autosaddler-prompt-assets/v1",
                **({"objective_mode": objective_mode} if objective_mode is not None else {}),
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
        raise TypeError(f"Meta-ARE prompt context {label} must be a non-empty list of strings")
    return tuple(value)


def _optional_strings(value: JsonValue | None, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise TypeError(f"Meta-ARE prompt context {label} must be a list of strings")
    return tuple(value)
