from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

from autosaddler.v3.core.domain import JsonValue, sha256_digest
from autosaddler.v3.core.ports import ScenarioComponents
from autosaddler.v3.harness.git import GitHarnessSpace
from autosaddler.v3.prompting.assets import prompt_source_entities
from autosaddler.v3.prompting.curriculum import CurriculumSupport
from autosaddler.v3.prompting.pareto import ParetoSupport
from autosaddler.v3.plugins.meta_are.config import RESEARCH_WRITABLE_PATHS, MetaARESettings
from autosaddler.v3.plugins.meta_are.evaluator import MetaAREEvaluator
from autosaddler.v3.plugins.meta_are.evidence import MetaAREEvidenceBuilder
from autosaddler.v3.plugins.meta_are.prompt_pack import (
    MetaAREPromptPack,
    curriculum_contracts,
    meta_are_prompt_composition_entity,
)
from autosaddler.v3.plugins.meta_are.runner import MetaARERunner
from autosaddler.v3.plugins.meta_are.verification import MetaAREVerifier
from autosaddler.v3.storage.local import LocalRunStore

REQUIRED_CAPABILITIES = frozenset({"read_workspace", "edit_workspace", "run_commands", "load_skills"})
# The methods whose sessions this plugin renders with benchmark-specific behaviour (as their research branches did).
ACTIVESADDLER_METHOD = "activesaddler"
PARETO_METHOD = "paretosaddler"
# Plugin prompt folders used only by one method's variant; other runs do not record them.
_CURRICULUM_PROMPTS = "curriculum"
_PARETO_PROMPTS = "pareto"


def build_meta_are_components(
    *,
    settings: Mapping[str, JsonValue],
    base_dir: Path,
    run_dir: Path,
    store: LocalRunStore,
    ledger: object,
) -> ScenarioComponents:
    del ledger
    resolved = MetaARESettings.from_mapping(settings, base_dir=base_dir)
    train_cases, development_cases = resolved.load_cases()
    verifier = MetaAREVerifier(
        import_check=resolved.import_check,
        verification_timeout_seconds=resolved.verification_timeout_seconds,
        train_case_ids=tuple(case.case_id for case in train_cases),
    )
    harness = GitHarnessSpace(
        source_repo=resolved.source_repo,
        base_revision=resolved.base_revision,
        store_root=run_dir / "candidates",
        worktree_root=run_dir / "worktrees",
        writable_paths=resolved.writable_paths,
        forbidden_paths=resolved.forbidden_paths,
        verifier=verifier,
    )
    runner = MetaARERunner(
        demo_filesystem_root=resolved.demo_filesystem_root,
        dataset_root=resolved.dataset_root,
        agent=resolved.agent,
        model=resolved.model,
        model_provider=resolved.model_provider,
        model_wire_api=resolved.model_wire_api,
        model_endpoint=resolved.model_endpoint,
        reasoning_effort=resolved.reasoning_effort,
        responses_runtime_sha256=resolved.responses_runtime_sha256,
        judge_model=resolved.judge_model,
        judge_provider=resolved.judge_provider,
        judge_endpoint=resolved.judge_endpoint,
        benchmark_config=resolved.benchmark_config,
        benchmark_split=resolved.benchmark_split,
        timeout_seconds=resolved.scenario_timeout_seconds,
        process_completion_grace_seconds=resolved.process_completion_grace_seconds,
        max_concurrent=resolved.max_concurrent,
    )

    def evaluator(*, pareto: bool = False) -> MetaAREEvaluator:
        return MetaAREEvaluator(
            harness_space=harness,
            runner=runner,
            evaluator_fingerprint=f"meta-are/v1:{resolved.execution_fingerprint}",
            artifact_root=run_dir,
            infrastructure_retries=resolved.infrastructure_retries,
            timeout_without_complete_usage=resolved.timeout_without_complete_usage,
            single_key_retries=pareto,
            cached_input_summary=pareto,
        )

    def prompt_pack(pareto: ParetoSupport | None = None) -> MetaAREPromptPack:
        return MetaAREPromptPack(
            store=store,
            writable_paths=resolved.writable_paths,
            capability_phase_iterations=resolved.capability_phase_iterations,
            capability_transition_mode=resolved.capability_transition_mode or "iterations",
            capability_phase_max_iterations=resolved.capability_phase_max_iterations,
            train_case_ids=tuple(case.case_id for case in train_cases),
            pareto=pareto,
        )

    components = ScenarioComponents(
        name="meta_are",
        version="1",
        harness_space=harness,
        evaluator=evaluator(),
        evidence_builder=MetaAREEvidenceBuilder(store=store),
        prompt_pack=prompt_pack(),
        train_cases=train_cases,
        development_cases=development_cases,
        required_capabilities=REQUIRED_CAPABILITIES,
        evaluation_repetitions=resolved.repetitions,
        resolved_entities=_resolved_entities(resolved, train_cases, development_cases),
        task_agent_usage=True,
        # The ParetoSaddler research branch's mutation scope (every app) is for ParetoSaddler runs only.
        required_method=PARETO_METHOD if resolved.writable_paths == RESEARCH_WRITABLE_PATHS else None,
    )
    return with_method_variants(
        components,
        store=store,
        pareto_evaluator=lambda: evaluator(pareto=True),
        pareto_prompt_pack=prompt_pack,
    )


def with_method_variants(
    components: ScenarioComponents,
    *,
    store: LocalRunStore,
    pareto_evaluator: Callable[[], object] | None = None,
    pareto_prompt_pack: Callable[[ParetoSupport], MetaAREPromptPack] | None = None,
) -> ScenarioComponents:
    """Add Meta-ARE's variants for the methods it renders with benchmark-specific behaviour, as their research
    branches did. Runs of other methods keep the components unchanged.

    ActiveSaddler (with the method's ``CurriculumSupport``): the curriculum sessions (``extract_patterns``,
    ``decide_arm``, ``score_arms``) end with Meta-ARE's own response contracts (``curriculum/prompts/``) and use the
    research branch's Meta-ARE output schema versions; the run records those contracts with the curriculum's
    provenance. The support builds the prompt pack and the provenance from them.

    ParetoSaddler (with the method's ``ParetoSupport``), Meta-ARE as the ParetoSaddler research branch ran it:

    * The prompt pack renders the Pareto methodology and the Meta-ARE Pareto prompts, the preparation session, the
      Pareto history fields and an ``objective_mode`` (see ``MetaAREPromptPack``).
    * The training evidence reports each repetition's priced cost and task-agent model usage, the observed and the
      requested repetitions.
    * The evaluator reruns each invalid (case, repetition) alone after the first runner attempt, and the normalized
      traces total cached input tokens.
    * The provenance records the Pareto prompt sources and compositions.

    The research branch made the evidence, retry and trace changes for every run; V3 makes them only for
    ParetoSaddler. ``pareto_evaluator`` and ``pareto_prompt_pack`` build the variant's evaluator and prompt pack;
    without them the components have no ParetoSaddler variant.
    """

    def variant(method: str, support: object) -> ScenarioComponents | None:
        if method == ACTIVESADDLER_METHOD and isinstance(support, CurriculumSupport):
            contracts = curriculum_contracts()
            provenance = support.provenance(components.prompt_pack, plugin_name=components.name, contracts=contracts)
            overlap = sorted(components.resolved_entities.keys() & provenance.keys())
            if overlap:
                raise ValueError(f"Curriculum provenance collides with Meta-ARE entities: {overlap}")
            return replace(
                components,
                prompt_pack=support.prompt_pack(components.prompt_pack, store, contracts),
                resolved_entities={**components.resolved_entities, **provenance},
            )
        if (
            method == PARETO_METHOD
            and isinstance(support, ParetoSupport)
            and pareto_evaluator is not None
            and pareto_prompt_pack is not None
        ):
            return replace(
                components,
                evaluator=pareto_evaluator(),  # type: ignore[arg-type]
                evidence_builder=MetaAREEvidenceBuilder(
                    store=store, pareto=support, repetitions=components.evaluation_repetitions
                ),
                prompt_pack=pareto_prompt_pack(support),
                resolved_entities=_pareto_entities(components.resolved_entities, support),
            )
        return None

    return replace(components, method_variant=variant)


def _prompt_entities(*, exclude: tuple[str, ...]) -> dict[str, str | Mapping[str, JsonValue]]:
    return prompt_source_entities(plugin_root=Path(__file__).parent, plugin_name="meta_are", exclude=exclude)


def _pareto_entities(
    entities: Mapping[str, object], support: ParetoSupport
) -> dict[str, object]:
    """The provenance of the ParetoSaddler variant: every prompt source it renders, and its compositions."""
    all_sources = _prompt_entities(exclude=(_CURRICULUM_PROMPTS,))
    result = dict(entities)
    inventory = dict(all_sources["resolved/prompts/assets.json"])  # type: ignore[arg-type]
    assets = list(inventory["assets"])  # type: ignore[arg-type]
    for source, text in support.methodology_sources().items():
        resolved_path = f"resolved/prompts/sources/{source}"
        result[resolved_path] = text
        assets.append(
            {
                "source": source,
                "resolved_path": resolved_path,
                "sha256": sha256_digest(text),
                "bytes": len(text.encode("utf-8")),
            }
        )
    inventory["assets"] = sorted(assets, key=lambda asset: asset["source"])
    result.update({key: value for key, value in all_sources.items() if key.startswith("resolved/prompts/sources/")})
    result["resolved/prompts/assets.json"] = inventory
    result["resolved/prompts/compositions.json"] = meta_are_prompt_composition_entity(support)
    return result


def _resolved_entities(settings, train_cases, development_cases):
    return {
        # The curriculum/ and pareto/ prompts are recorded only by the ActiveSaddler and ParetoSaddler variants (see
        # with_method_variants), so the prompt provenance of every other run stays as it was.
        **_prompt_entities(exclude=(_CURRICULUM_PROMPTS, _PARETO_PROMPTS)),
        "resolved/prompts/compositions.json": meta_are_prompt_composition_entity(),
        "resolved/sources/harness.json": {
            "type": "git",
            "source_repo": str(settings.source_repo),
            "base_revision": settings.base_revision,
            "pyproject_sha256": settings.pyproject_sha256,
            "uv_lock_sha256": settings.uv_lock_sha256,
            "execution_fingerprint": settings.execution_fingerprint,
        },
        "resolved/sources/dataset.json": {
            "type": "local_only",
            "root": str(settings.dataset_root),
            "source_revision": settings.dataset_source_revision,
            "source_descriptor": str(settings.dataset_source_descriptor),
            "content_digest": settings.dataset_digest,
            "train_manifest": str(settings.train_manifest),
            "development_manifest": str(settings.development_manifest),
            "test_manifest": str(settings.test_manifest),
            "train": [{"case_id": case.case_id, **dict(case.payload)} for case in train_cases],
            "development": [{"case_id": case.case_id, **dict(case.payload)} for case in development_cases],
            "test": {
                "state": "opaque_to_optimizer",
                "manifest_opened": True,
                "payloads_opened": False,
                "case_count": settings.test_case_count,
            },
        },
        "resolved/sources/demo_filesystem.json": {
            "root": str(settings.demo_filesystem_root),
            "source_revision": settings.demo_filesystem_source_revision,
            "source_descriptor": str(settings.demo_filesystem_source_descriptor),
            "manifest": str(settings.demo_filesystem_manifest),
            "content_digest": settings.demo_filesystem_digest,
        },
        "resolved/benchmark.json": {
            "config": settings.benchmark_config,
            "split": settings.benchmark_split,
            "agent": settings.agent,
            "model": settings.model,
            "model_provider": settings.model_provider,
            "model_wire_api": settings.model_wire_api,
            "model_endpoint": settings.model_endpoint,
            "reasoning_effort": settings.reasoning_effort,
            "responses_runtime_sha256": settings.responses_runtime_sha256,
            "judge_model": settings.judge_model,
            "judge_provider": settings.judge_provider,
            "judge_endpoint": settings.judge_endpoint,
            "timeout_seconds": settings.scenario_timeout_seconds,
            "process_completion_grace_seconds": settings.process_completion_grace_seconds,
            "repetitions": settings.repetitions,
            "max_concurrent": settings.max_concurrent,
            "infrastructure_retries": settings.infrastructure_retries,
        },
        "resolved/mutation_scope.json": {
            "writable_paths": [path.as_posix() for path in settings.writable_paths],
            "forbidden_paths": [path.as_posix() for path in settings.forbidden_paths],
            "capability_phase_iterations": settings.capability_phase_iterations,
            **(
                {
                    "capability_transition_mode": settings.capability_transition_mode,
                    "capability_phase_max_iterations": settings.capability_phase_max_iterations,
                }
                if settings.capability_transition_mode is not None
                else {}
            ),
            "verification_timeout_seconds": settings.verification_timeout_seconds,
        },
    }
