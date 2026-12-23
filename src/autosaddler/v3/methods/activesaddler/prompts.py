"""ActiveSaddler's curriculum prompts on top of any benchmark's prompt pack.

Ported from the research branch's Meta-ARE prompt pack. A session whose context carries
``task_selection.prompt_overlay == "failure_pattern_curriculum"`` is rendered by the benchmark first, then extended:

* ``evolve``, ``diagnose_patch`` and ``reflect``: the curriculum system context is added to the session's system
  assets and the session's curriculum context to its task assets. Except for ``evolve`` (as in the research branch,
  the working harness is chosen without the failure-pattern registry), the registry is added to the workspace under
  ``.autosaddler/curriculum/``.
* ``decide_arm``, ``score_arms`` and ``extract_patterns``: the benchmark has no such session, so the overlay derives
  one from the benchmark's ``reflect`` session (its system assets, history bundle, skills and capabilities) and
  replaces the task prompt and output schema with the curriculum's method and response contract. Pattern
  extraction also gets the training evidence before and after the patch, read and checked by the benchmark.

``CurriculumPromptOverlay`` applies the curriculum prompts in two ways. On a benchmark without a variant for the
method it is the recipe's prompt overlay, with the generic response contracts and output schema versions. It is also
the recipe's ``method_support`` (a ``prompting.curriculum.CurriculumSupport``): a benchmark with its own contracts
supplies them through its variant for the method (``ScenarioComponents.method_variant``), which builds its prompt
pack and provenance from them; Meta-ARE does, with the research branch's contracts. For a benchmark whose prompt pack
reports its compositions (``prompting.overlays.ComposablePromptPack``), every extended session is composed from
prompt assets as in the research branch, and its ``.autosaddler/prompt_assets.json`` lists every asset the session
receives. The asset IDs and source names are those of the research branch (``shared/curriculum_methodology/...``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from autosaddler.v3.core.domain import Evaluation, JsonValue, canonical_json, sha256_digest, to_json_value
from autosaddler.v3.core.events import RunEvent
from autosaddler.v3.core.ports import PromptPack
from autosaddler.v3.core.serde import evaluation_from
from autosaddler.v3.methods.activesaddler.curriculum import (
    CURRICULUM_PROMPT_OVERLAY,
    CURRICULUM_SESSION_KINDS,
    CurriculumState,
    FailurePattern,
    activity_ema,
    case_status,
    failed_cases,
    status_of,
)
from autosaddler.v3.methods.activesaddler.steps import (
    PROMPT_OVERLAY_KEY,
    TASK_SELECTION_CONTEXT_KEY,
    deferred_obligation_id,
    deferred_state_parts,
    events_without_state,
)
from autosaddler.v3.prompting.assets import (
    PromptAsset,
    PromptComposition,
    load_prompt_asset,
    prompt_assets_manifest,
    prompt_composition_record,
    resolve_prompt_composition,
)
from autosaddler.v3.prompting.curriculum import CurriculumContract
from autosaddler.v3.prompting.history import HISTORY_ROOT
from autosaddler.v3.prompting.models import SessionSpec
from autosaddler.v3.prompting.overlays import PROMPT_ASSETS_PATH, ComposablePromptPack
from autosaddler.v3.storage.local import LocalRunStore

if TYPE_CHECKING:
    from autosaddler.v3.core.ports import ScenarioComponents

ASSET_ROOT = Path(__file__).parent / "assets"
# The research branch's name for the curriculum prompt sources; asset sources are recorded under it.
SOURCE_ROOT = "shared/curriculum_methodology"
RESOLVED_ROOT = "resolved/prompts/curriculum"
CURRICULUM_ROOT = ".autosaddler/curriculum"
EVIDENCE_BEFORE_PATH = ".autosaddler/training_evidence_before.json"
EVIDENCE_AFTER_PATH = ".autosaddler/training_evidence_after.json"
_SYSTEM_ASSET = ("system/curriculum-system.md", "methodology.system.curriculum")
# Sessions the benchmark renders, and the curriculum context each gets.
_CONTEXT_ASSETS = {
    "evolve": "prompts/evolve-context.md",
    "diagnose_patch": "prompts/diagnose-context.md",
    "reflect": "prompts/reflect-context.md",
}
_METHOD_NAMES = {
    "extract_patterns": "extract-patterns",
    "decide_arm": "decide-arm",
    "score_arms": "score-arms",
}
# Sessions the curriculum adds, and their skills (after the benchmark's reflection skills, as in the research branch).
_SESSION_SKILLS = {
    "extract_patterns": ("symptom-extract", "symptom-normalize"),
    "decide_arm": (),
    "score_arms": ("progress-scoring",),
}
# The output schema versions of benchmarks without their own contracts.
_GENERIC_SCHEMA_VERSIONS = {
    "extract_patterns": "autosaddler-pattern-extraction/v1",
    "decide_arm": "autosaddler-arm-decision/v1",
    "score_arms": "autosaddler-arm-scoring/v1",
}
_PULL_KINDS = {
    "accepted": "patched",
    "declined": "patched",
    "no_training_failures": "all_pass_skip",
    "mutation_rejected": "failed_attempt",
}


class CurriculumPromptOverlay:
    """Adds the curriculum prompts to a benchmark's prompt pack (see the module docstring).

    The recipe's prompt overlay for a benchmark without a variant for the method (generic contracts), and its
    ``method_support`` (``prompting.curriculum.CurriculumSupport``) for a benchmark's variant with its own contracts.
    """

    name = CURRICULUM_PROMPT_OVERLAY

    def __init__(self, *, failure_rule: str, reflection_context: bool = True) -> None:
        self.failure_rule = failure_rule
        self.reflection_context = reflection_context

    def wrap(self, prompt_pack: PromptPack, store: LocalRunStore) -> PromptPack:
        return self.prompt_pack(prompt_pack, store, {})

    def resolved_entities(self, scenario: "ScenarioComponents") -> dict[str, str | Mapping[str, JsonValue]]:
        """The curriculum prompt sources and compositions on a benchmark the overlay wraps."""
        return self.provenance(scenario.prompt_pack, plugin_name=scenario.name, contracts={})

    def prompt_pack(
        self, base: PromptPack, store: LocalRunStore, contracts: Mapping[str, CurriculumContract]
    ) -> PromptPack:
        return CurriculumPromptPack(base, store, failure_rule=self.failure_rule, contracts=contracts)

    def provenance(
        self, base: PromptPack, *, plugin_name: str, contracts: Mapping[str, CurriculumContract]
    ) -> dict[str, str | Mapping[str, JsonValue]]:
        """The curriculum prompt sources and compositions, recorded under ``resolved/prompts/curriculum/``."""
        return curriculum_resolved_entities(
            base, plugin_name=plugin_name, reflection_context=self.reflection_context, contracts=contracts
        )


class CurriculumPromptPack:
    def __init__(
        self,
        base: PromptPack,
        store: LocalRunStore,
        *,
        failure_rule: str,
        contracts: Mapping[str, CurriculumContract] | None = None,
    ) -> None:
        self.base = base
        self.store = store
        self.failure_rule = failure_rule
        self.contracts = session_contracts(contracts or {})

    def session(self, kind: str, context: Mapping[str, JsonValue]) -> SessionSpec:
        curriculum = is_curriculum_context(context)
        if kind in CURRICULUM_SESSION_KINDS:
            if not curriculum:
                raise ValueError(f"The {kind} session requires the {CURRICULUM_PROMPT_OVERLAY} prompt overlay")
            return self._curriculum_session(kind, context)
        if not curriculum or kind not in _CONTEXT_ASSETS:
            return self.base.session(kind, context)
        system = _asset(*_SYSTEM_ASSET)
        task = _context_asset(kind)
        if isinstance(self.base, ComposablePromptPack):
            spec, composition = self.base.composed_session(kind, context)
            extension = _extended(composition, system_assets=(system,), task_assets=(task,))
        else:
            spec, extension = self.base.session(kind, context), None
        files = dict(spec.workspace_files)
        if kind != "evolve":
            files.update(self._bundle(kind, context))
        return _rendered(spec, extension, files, system=system, tasks=(task,), append_task=True)

    def _curriculum_session(self, kind: str, context: Mapping[str, JsonValue]) -> SessionSpec:
        system = _asset(*_SYSTEM_ASSET)
        contract = self.contracts[kind]
        tasks = (_method_asset(kind), contract.asset)
        skills = {name: (_skill_asset(name),) for name in _SESSION_SKILLS[kind]}
        if isinstance(self.base, ComposablePromptPack):
            base, composition = self.base.composed_session("reflect", context)
            extension = _extended(
                composition, system_assets=(system,), task_assets=tasks, skill_assets=skills, replace_tasks=True
            )
        else:
            base, extension = self.base.session("reflect", context), None
        overlapping = sorted(skills.keys() & base.skills.keys())
        if overlapping:
            raise ValueError(f"The benchmark's reflect session already has curriculum skills: {overlapping}")
        task_selection = _task_selection(context)
        files = dict(base.workspace_files)
        files.update(self._bundle(kind, context))
        if kind == "extract_patterns":
            files[EVIDENCE_BEFORE_PATH] = self._evidence(task_selection.get("train_before_evidence"))
            files[EVIDENCE_AFTER_PATH] = self._evidence(task_selection.get("train_after_evidence"))
            failing = [
                str(item["case_id"])
                for key in ("pre_patch_failures", "post_patch_failures")
                for item in _case_records(context.get(key), key)
            ]
            schema = pattern_extraction_schema(contract.schema_version, failing)
        elif kind == "decide_arm":
            schema = arm_decision_schema(contract.schema_version)
        else:
            schema = arm_scoring_schema(contract.schema_version, _strings(task_selection.get("arm_ids")))
        spec = _rendered(base, extension, files, system=system, tasks=tasks, skills=skills, append_task=False)
        return replace(spec, kind=kind, output_schema=schema, mutation_label=None)

    def _bundle(self, kind: str, context: Mapping[str, JsonValue]) -> dict[str, str]:
        events = self.store.events()
        if kind == "extract_patterns":
            # As ``CurriculumUpdates`` does, leave out the state the extraction itself recorded, so a run stopped
            # after part of it renders the same session on resume.
            iteration = context.get("iteration")
            candidate_ids = context.get("candidate_ids")
            if isinstance(iteration, bool) or not isinstance(iteration, int):
                raise TypeError("Pattern extraction context requires an integer iteration")
            if not isinstance(candidate_ids, list) or len(candidate_ids) != 1 or not isinstance(candidate_ids[0], str):
                raise TypeError("Pattern extraction context requires one candidate ID")
            obligation_id = deferred_obligation_id(iteration, candidate_ids[0], kind)
            events = events_without_state(events, self.store.run_id, deferred_state_parts(obligation_id))
        return build_curriculum_bundle(events, context, failure_rule=self.failure_rule)

    def _evidence(self, raw_artifact: JsonValue | None) -> str:
        if isinstance(self.base, ComposablePromptPack):
            # The benchmark checks the digest and its own evidence schema.
            return self.base.read_evidence(raw_artifact)
        if not isinstance(raw_artifact, Mapping):
            raise TypeError("Pattern extraction requires the training evidence artifacts")
        uri = raw_artifact.get("uri")
        digest = raw_artifact.get("sha256")
        if not isinstance(uri, str) or not isinstance(digest, str):
            raise TypeError("Training evidence artifacts require a uri and a sha256")
        payload = (self.store.run_dir / uri).read_bytes()
        if sha256_digest(payload) != digest:
            raise ValueError(f"Training evidence digest drift: {uri}")
        return payload.decode("utf-8")


def session_contracts(own: Mapping[str, CurriculumContract]) -> dict[str, CurriculumContract]:
    """The response contract of each curriculum session: the benchmark's own (from its variant), or the generic one."""
    unknown = sorted(own.keys() - CURRICULUM_SESSION_KINDS)
    if unknown:
        raise ValueError(f"The benchmark supplies contracts for unknown curriculum sessions: {unknown}")
    return {
        kind: own[kind]
        if kind in own
        else CurriculumContract(asset=_contract_asset(kind), schema_version=_GENERIC_SCHEMA_VERSIONS[kind])
        for kind in sorted(CURRICULUM_SESSION_KINDS)
    }


def is_curriculum_context(context: Mapping[str, JsonValue]) -> bool:
    value = context.get(TASK_SELECTION_CONTEXT_KEY)
    overlay = value.get(PROMPT_OVERLAY_KEY) if isinstance(value, Mapping) else None
    if overlay is not None and overlay != CURRICULUM_PROMPT_OVERLAY:
        raise ValueError(f"Unknown prompt overlay {overlay!r}")
    return overlay == CURRICULUM_PROMPT_OVERLAY


def curriculum_resolved_entities(
    prompt_pack: PromptPack,
    *,
    plugin_name: str,
    reflection_context: bool,
    contracts: Mapping[str, CurriculumContract] | None = None,
) -> dict[str, str | Mapping[str, JsonValue]]:
    """The curriculum's prompt provenance, laid out as in the research branch.

    ``sources/`` holds every curriculum prompt source (the method's under ``shared/curriculum_methodology/``, the
    benchmark's own contracts under ``plugins/<plugin>/``), ``assets.json`` lists them, and, for a benchmark that
    reports its compositions, ``compositions.json`` records the extended compositions. ``contracts`` are the
    benchmark's own (from its variant for the method); the others are generic.
    """
    sources: dict[str, str] = {
        f"{SOURCE_ROOT}/{path.relative_to(ASSET_ROOT).as_posix()}": path.read_text(encoding="utf-8")
        for path in sorted(ASSET_ROOT.rglob("*.md"))
    }
    contracts = session_contracts(contracts or {})
    for contract in contracts.values():
        if not contract.asset.source.startswith(SOURCE_ROOT + "/"):
            sources[contract.asset.source] = contract.asset.content
    entities: dict[str, str | Mapping[str, JsonValue]] = {}
    inventory: list[dict[str, JsonValue]] = []
    for source, text in sorted(sources.items()):
        resolved_path = f"{RESOLVED_ROOT}/sources/{source}"
        entities[resolved_path] = text
        inventory.append(
            {
                "source": source,
                "resolved_path": resolved_path,
                "sha256": sha256_digest(text),
                "bytes": len(text.encode("utf-8")),
            }
        )
    entities[f"{RESOLVED_ROOT}/assets.json"] = {
        "schema_version": "autosaddler-prompt-source-assets/v1",
        "plugin": plugin_name,
        "assets": cast(JsonValue, inventory),
    }
    if isinstance(prompt_pack, ComposablePromptPack):
        compositions: dict[str, PromptComposition] = {}
        system = _asset(*_SYSTEM_ASSET)
        base_compositions = prompt_pack.prompt_compositions()
        extended_kinds = {"evolve", "diagnose_patch", *(("reflect",) if reflection_context else ())}
        for name, composition in base_compositions.items():
            kind = name.split(".")[0]
            if kind in extended_kinds:
                compositions[f"{name}.curriculum"] = _extended(
                    composition, system_assets=(system,), task_assets=(_context_asset(kind),)
                )
        reflect = base_compositions.get("reflect")
        if reflect is not None:
            for kind, contract in contracts.items():
                compositions[kind] = _extended(
                    reflect,
                    system_assets=(system,),
                    task_assets=(_method_asset(kind), contract.asset),
                    skill_assets={name: (_skill_asset(name),) for name in _SESSION_SKILLS[kind]},
                    replace_tasks=True,
                )
        if compositions:
            entities[f"{RESOLVED_ROOT}/compositions.json"] = prompt_composition_record(
                plugin_name=plugin_name,
                compositions={
                    name: resolve_prompt_composition(composition) for name, composition in compositions.items()
                },
            )
    return entities


# --- output schemas -------------------------------------------------------------------------------------------------


def pattern_extraction_schema(schema_version: str, failing_case_ids: Sequence[str]) -> Mapping[str, JsonValue]:
    text: dict[str, JsonValue] = {"type": "string", "minLength": 1}
    return {
        "type": "object",
        "required": ["schema_version", "new_patterns", "tags"],
        "properties": {
            "schema_version": {"const": schema_version},
            "new_patterns": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["key", "label"],
                    "properties": {"key": text, "label": text},
                    "additionalProperties": False,
                },
            },
            "tags": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["case_id", "source", "pattern_refs", "root_cause"],
                    "properties": {
                        "case_id": {"type": "string", "enum": list(dict.fromkeys(failing_case_ids))},
                        "source": {"type": "string", "enum": ["pre_patch", "post_patch"]},
                        "pattern_refs": {"type": "array", "items": text, "minItems": 1, "uniqueItems": True},
                        "root_cause": text,
                    },
                    "additionalProperties": False,
                },
            },
        },
        "additionalProperties": False,
    }


def arm_decision_schema(schema_version: str) -> Mapping[str, JsonValue]:
    return {
        "type": "object",
        "required": ["schema_version", "action", "rationale"],
        "properties": {
            "schema_version": {"const": schema_version},
            "action": {"type": "string", "enum": ["pull", "draw"]},
            "rationale": {"type": "string", "minLength": 1},
        },
        "additionalProperties": False,
    }


def arm_scoring_schema(schema_version: str, arm_ids: Sequence[str]) -> Mapping[str, JsonValue]:
    unit: dict[str, JsonValue] = {"type": "number", "minimum": 0, "maximum": 1}
    return {
        "type": "object",
        "required": ["schema_version", "scores"],
        "properties": {
            "schema_version": {"const": schema_version},
            "scores": {
                "type": "array",
                "minItems": len(arm_ids),
                "maxItems": len(arm_ids),
                "items": {
                    "type": "object",
                    "required": ["pattern_id", "severity", "fixability", "breadth", "side_effect", "rationale"],
                    "properties": {
                        "pattern_id": {"type": "string", "enum": list(arm_ids)},
                        "severity": unit,
                        "fixability": unit,
                        "breadth": unit,
                        "side_effect": unit,
                        "rationale": {"type": "string", "minLength": 1},
                    },
                    "additionalProperties": False,
                },
            },
        },
        "additionalProperties": False,
    }


# --- the failure-pattern registry as workspace files ------------------------------------------------------------------


def build_curriculum_bundle(
    events: Sequence[RunEvent],
    context: Mapping[str, JsonValue],
    *,
    failure_rule: str,
) -> dict[str, str]:
    """Render the replayed failure-pattern registry as read-only workspace files."""
    curriculum = _task_selection(context)
    eta = curriculum.get("ema_eta")
    if isinstance(eta, bool) or not isinstance(eta, (int, float)):
        raise TypeError("Curriculum context requires a numeric ema_eta")
    state = CurriculumState.replay(events)
    iterations = _iteration_outcomes(events, state, failure_rule)
    files: dict[str, str] = {}
    case_paths = {
        case_id: f"{CURRICULUM_ROOT}/cases/{sha256_digest(case_id).removeprefix('sha256:')}.json"
        for case_id in sorted(state.executed_case_ids)
    }
    for case_id, case_path in case_paths.items():
        files[case_path] = _json(_case_history(case_id, state, iterations))
    cases_path = f"{CURRICULUM_ROOT}/cases.json"
    files[cases_path] = _json({"schema_version": "autosaddler-curriculum-cases/v1", "case_history_paths": case_paths})
    table: list[dict[str, JsonValue]] = []
    for pattern_id, pattern in state.patterns.items():
        name = _safe_name(pattern_id)
        detail_path = f"{CURRICULUM_ROOT}/patterns/{name}.json"
        pull_path = f"{CURRICULUM_ROOT}/pull_history/{name}.json"
        pattern_case_paths = {case_id: case_paths[case_id] for case_id in pattern.case_ids if case_id in case_paths}
        activity = activity_ema(pattern.observations, float(eta))
        latest = max(pattern.scores, key=lambda item: item.iteration, default=None)
        table.append(
            {
                "pattern_id": pattern_id,
                "label": pattern.label,
                "activity": activity,
                "observations": to_json_value(pattern.observations),
                "num_observations": len(pattern.observations),
                "num_cases": len(pattern.case_ids),
                "last_observed_iteration": pattern.last_observed_iteration,
                "created_iteration": pattern.created_iteration,
                "case_ids": list(pattern.case_ids),
                "latest_score": to_json_value(latest),
                "latest_score_value": latest.value if latest is not None else None,
                "detail_path": detail_path,
                "pull_history_path": pull_path,
                "case_history_paths": cast(JsonValue, pattern_case_paths),
            }
        )
        files[detail_path] = _json(
            {
                "schema_version": "autosaddler-curriculum-pattern/v1",
                "pattern_id": pattern_id,
                "label": pattern.label,
                "created_iteration": pattern.created_iteration,
                "activity": activity,
                "tags": to_json_value(pattern.tags),
                "observations": to_json_value(pattern.observations),
                "scores": to_json_value(pattern.scores),
                "case_history_paths": cast(JsonValue, pattern_case_paths),
            }
        )
        files[pull_path] = _json(
            {
                "schema_version": "autosaddler-curriculum-pull-history/v1",
                "pattern_id": pattern_id,
                "pulls": _pull_records(state, pattern, iterations),
            }
        )
    table.sort(key=lambda item: (-cast(float, item["activity"]), str(item["pattern_id"])))
    patterns_path = f"{CURRICULUM_ROOT}/patterns.json"
    files[patterns_path] = _json({"schema_version": "autosaddler-curriculum-patterns/v1", "patterns": table})
    decisions_path = f"{CURRICULUM_ROOT}/decisions.json"
    files[decisions_path] = _json(
        {
            "schema_version": "autosaddler-curriculum-decisions/v1",
            "decisions": [dict(state.decisions[key]) for key in sorted(state.decisions)],
            "draw_epochs": [
                {"epoch": item.epoch, "opened_iteration": item.opened_iteration, "case_ids": list(item.case_ids)}
                for item in state.draw_epochs
            ],
        }
    )
    files[f"{CURRICULUM_ROOT}/manifest.json"] = _json(
        {
            "schema_version": "autosaddler-curriculum-manifest/v1",
            "iteration": context.get("iteration"),
            "settings": to_json_value(curriculum),
            "num_patterns": len(state.patterns),
            "num_executed_cases": len(state.executed_case_ids),
            "draw_epoch": state.draw_epoch,
            "num_probe_points": len(state.probe_points),
            "entry_points": {"patterns": patterns_path, "decisions": decisions_path, "cases": cases_path},
            "files": sorted(files),
        }
    )
    return files


def _pull_records(
    state: CurriculumState,
    pattern: FailurePattern,
    iterations: Mapping[int, Mapping[str, JsonValue]],
) -> list[JsonValue]:
    """Every pull of one arm: patch intent, development impact, per-case results, and lessons."""
    records: list[JsonValue] = []
    for pull in state.pulls:
        if pull.pattern_id != pattern.pattern_id:
            continue
        record = iterations.get(pull.iteration, {})
        outcome = record.get("outcome")
        records.append(
            {
                "iteration": pull.iteration,
                "case_ids": list(pull.case_ids),
                "kind": _PULL_KINDS.get(str(outcome), "in_progress"),
                "outcome": outcome,
                "working_parent_candidate_id": record.get("working_parent_candidate_id"),
                "candidate_id": record.get("candidate_id"),
                "diagnosis": record.get("diagnosis"),
                "patch_intent": record.get("patch_intent"),
                "parent_development_aggregate": record.get("parent_development_aggregate"),
                "candidate_development_aggregate": record.get("candidate_development_aggregate"),
                "case_outcomes": record.get("case_outcomes", []),
                "lessons": record.get("lessons", []),
                "history_iteration_path": f"{HISTORY_ROOT}/iterations/{pull.iteration:04d}.json",
            }
        )
    return records


def _case_history(
    case_id: str,
    state: CurriculumState,
    iterations: Mapping[int, Mapping[str, JsonValue]],
) -> dict[str, JsonValue]:
    """Per-case history across iterations."""
    evaluations: list[JsonValue] = []
    for iteration in sorted(iterations):
        record = iterations[iteration]
        case_outcome = next(
            (
                item
                for item in cast(list[Mapping[str, JsonValue]], record.get("case_outcomes", []))
                if item.get("case_id") == case_id
            ),
            None,
        )
        if case_outcome is None:
            continue
        evaluations.append(
            {
                "iteration": iteration,
                "draw_epoch": sum(1 for item in state.draw_epochs if item.opened_iteration <= iteration),
                "sampling_action": record.get("sampling_action"),
                "pulled_arm_id": record.get("pulled_arm_id"),
                "outcome": record.get("outcome"),
                "working_parent_candidate_id": record.get("working_parent_candidate_id"),
                "candidate_id": record.get("candidate_id"),
                "diagnosis": record.get("diagnosis"),
                "patch_intent": record.get("patch_intent"),
                **dict(case_outcome),
                "lessons": [
                    lesson
                    for lesson in cast(list[Mapping[str, JsonValue]], record.get("lessons", []))
                    if case_id in cast(list[JsonValue], lesson.get("evidence_case_ids") or [])
                ],
            }
        )
    return {
        "schema_version": "autosaddler-curriculum-case/v1",
        "case_id": case_id,
        "pattern_ids": [pattern_id for pattern_id, pattern in state.patterns.items() if case_id in pattern.case_ids],
        "evaluations": evaluations,
    }


def _iteration_outcomes(
    events: Sequence[RunEvent],
    state: CurriculumState,
    failure_rule: str,
) -> dict[int, dict[str, JsonValue]]:
    """Per-iteration batch, outcome, patch intent, per-case results, lessons, and development aggregates."""
    records: dict[int, dict[str, JsonValue]] = {}
    evaluations: dict[str, Evaluation] = {}
    for event in events:
        payload = event.payload
        if event.event_type == "EvaluationCompleted":
            evaluation = evaluation_from(payload.get("evaluation"))
            evaluations[evaluation.evaluation_id] = evaluation
            continue
        if event.event_type == "BatchSampled":
            key = payload.get("iteration")
            provenance = payload.get("provenance")
            provenance = provenance if isinstance(provenance, Mapping) else {}
            fields = {
                "case_ids": payload.get("case_ids"),
                "sampling_action": provenance.get("action"),
                "pulled_arm_id": provenance.get("chosen_arm"),
            }
        elif event.event_type == "IterationCompleted":
            key = payload.get("iteration")
            fields = {"outcome": payload.get("outcome")}
        elif event.event_type == "ExtensionStateChanged" and payload.get("namespace") == "autosaddler.lessons":
            key = payload.get("owning_iteration")
            fields = {"lessons": payload.get("lessons", [])}
        elif event.event_type == "DeferredWorkScheduled" and payload.get("session_kind") == "reflect":
            key = payload.get("owning_iteration")
            feedback = payload.get("task_selection_feedback")
            feedback = feedback if isinstance(feedback, Mapping) else {}
            fields = {
                name: payload.get(name)
                for name in (
                    "working_parent_candidate_id",
                    "candidate_id",
                    "diagnosis",
                    "train_before_case_scores",
                    "train_after_case_scores",
                    "candidate_development_aggregate",
                    "parent_development_aggregate",
                )
            }
            fields["patch_intent"] = feedback.get("patch_intent")
            fields["train_before_evaluation_id"] = feedback.get("train_before_evaluation_id")
            fields["train_after_evaluation_id"] = feedback.get("train_after_evaluation_id")
        else:
            continue
        if isinstance(key, bool) or not isinstance(key, int):
            raise TypeError(f"{event.event_type} event must contain an integer iteration")
        records.setdefault(key, {}).update(fields)
    for iteration, record in records.items():
        record["case_outcomes"] = _case_outcomes(iteration, record, state, evaluations, failure_rule)
        record.pop("train_before_evaluation_id", None)
        record.pop("train_after_evaluation_id", None)
    return records


def _case_outcomes(
    iteration: int,
    record: Mapping[str, JsonValue],
    state: CurriculumState,
    evaluations: Mapping[str, Evaluation],
    failure_rule: str,
) -> list[JsonValue]:
    """Per-case status, scores, and the failure-pattern tags (with root causes) of one iteration."""
    before = record.get("train_before_case_scores")
    after = record.get("train_after_case_scores")
    before_evaluation = evaluations.get(str(record.get("train_before_evaluation_id")))
    after_evaluation = evaluations.get(str(record.get("train_after_evaluation_id")))
    failed_before = failed_cases(before_evaluation, failure_rule) if before_evaluation is not None else None
    failed_after = failed_cases(after_evaluation, failure_rule) if after_evaluation is not None else None
    outcomes: list[JsonValue] = []
    for case_id in cast(list[str], record.get("case_ids") or []):
        before_score = before.get(case_id) if isinstance(before, Mapping) else None
        after_score = after.get(case_id) if isinstance(after, Mapping) else None
        status: str | None
        if failed_before is not None and failed_after is not None:
            status = status_of(case_id in failed_before, case_id in failed_after)
        elif isinstance(before_score, (int, float)) and isinstance(after_score, (int, float)):
            status = case_status(float(before_score), float(after_score))
        elif record.get("outcome") == "no_training_failures":
            status = "passing_before_patch"
        else:
            status = None
        outcomes.append(
            {
                "case_id": case_id,
                "status": status,
                "train_before_score": before_score,
                "train_after_score": after_score,
                "pattern_tags": [
                    {"pattern_id": pattern_id, "source": tag.source, "root_cause": tag.root_cause}
                    for pattern_id, pattern in state.patterns.items()
                    for tag in pattern.tags
                    if tag.iteration == iteration and tag.case_id == case_id
                ],
            }
        )
    return outcomes


# --- helpers --------------------------------------------------------------------------------------------------------


def _asset(relative_path: str, asset_id: str) -> PromptAsset:
    return load_prompt_asset(
        root=ASSET_ROOT,
        relative_path=relative_path,
        asset_id=asset_id,
        source=f"{SOURCE_ROOT}/{relative_path}",
    )


def _context_asset(kind: str) -> PromptAsset:
    return _asset(_CONTEXT_ASSETS[kind], f"methodology.prompt.{kind}.curriculum_context")


def _method_asset(kind: str) -> PromptAsset:
    return _asset(f"prompts/{_METHOD_NAMES[kind]}-method.md", f"methodology.prompt.{kind}")


def _contract_asset(kind: str) -> PromptAsset:
    return _asset(f"prompts/{_METHOD_NAMES[kind]}-contract.md", f"methodology.prompt.{kind}.contract")


def _skill_asset(name: str) -> PromptAsset:
    return _asset(f"skills/{name}/SKILL.md", f"methodology.skill.{name}")


def _extended(
    composition: PromptComposition,
    *,
    system_assets: tuple[PromptAsset, ...],
    task_assets: tuple[PromptAsset, ...],
    skill_assets: Mapping[str, tuple[PromptAsset, ...]] | None = None,
    replace_tasks: bool = False,
) -> PromptComposition:
    """The benchmark's composition with the curriculum's assets after its own system, task and skill assets."""
    system = (*composition.system_assets, *system_assets)
    tasks = task_assets if replace_tasks else (*composition.task_assets, *task_assets)
    skills = {**composition.skill_assets, **(skill_assets or {})}
    assets = (*system, *tasks, *(asset for group in skills.values() for asset in group))
    # Replacements used only by task assets that a derived session drops do not apply to it.
    replacements = {
        name: value
        for name, value in composition.replacements.items()
        if any("{{" + name + "}}" in asset.content for asset in assets)
    }
    return PromptComposition(
        system_assets=system, task_assets=tasks, skill_assets=skills, replacements=replacements
    )


def _rendered(
    spec: SessionSpec,
    composition: PromptComposition | None,
    files: dict[str, str],
    *,
    system: PromptAsset,
    tasks: tuple[PromptAsset, ...],
    skills: Mapping[str, tuple[PromptAsset, ...]] | None = None,
    append_task: bool,
) -> SessionSpec:
    """The benchmark's session with the curriculum's prompts, skills and workspace files."""
    if composition is not None:
        resolved = resolve_prompt_composition(composition)
        files[PROMPT_ASSETS_PATH] = prompt_assets_manifest(resolved)
        return replace(
            spec,
            system_context=resolved.system_context,
            task_prompt=resolved.task_prompt,
            skills=resolved.skills,
            workspace_files=files,
        )
    # A prompt pack that does not report its compositions: append the curriculum's text to the rendered session.
    own = resolve_prompt_composition(
        PromptComposition(system_assets=(system,), task_assets=tasks, skill_assets=skills or {})
    )
    return replace(
        spec,
        system_context=_joined(spec.system_context, own.system_context),
        task_prompt=_joined(spec.task_prompt, own.task_prompt) if append_task else own.task_prompt,
        skills={**spec.skills, **own.skills},
        workspace_files=files,
    )


def _joined(text: str, addition: str) -> str:
    return text.rstrip("\n") + "\n\n" + addition.rstrip("\n") + "\n"


def _task_selection(context: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    value = context.get(TASK_SELECTION_CONTEXT_KEY)
    if not isinstance(value, Mapping):
        raise TypeError("Curriculum sessions require a task_selection context object")
    return value


def _case_records(value: JsonValue | None, label: str) -> list[Mapping[str, JsonValue]]:
    if not isinstance(value, list) or any(
        not isinstance(item, Mapping) or not isinstance(item.get("case_id"), str) for item in value
    ):
        raise TypeError(f"Prompt context {label} must be a list of case records")
    return [item for item in value if isinstance(item, Mapping)]


def _strings(value: JsonValue | None) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise TypeError("task_selection.arm_ids must be a list of strings")
    return [str(item) for item in value]


def _json(value: Mapping[str, JsonValue]) -> str:
    return canonical_json(value) + "\n"


def _safe_name(pattern_id: str) -> str:
    if not pattern_id or Path(pattern_id).name != pattern_id or pattern_id.startswith("."):
        raise ValueError(f"Unsafe curriculum pattern ID: {pattern_id}")
    return pattern_id
