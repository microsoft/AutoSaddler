"""The Terminal-Bench 2.0 plugin: Terminus-2 agent harness candidates evaluated with Harbor."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from autosaddler.v3.core.domain import JsonValue
from autosaddler.v3.core.ports import ScenarioComponents
from autosaddler.v3.harness.git import GitHarnessSpace
from autosaddler.v3.plugins.terminal_bench_2.config import TerminalBench2Settings, harbor_version
from autosaddler.v3.plugins.terminal_bench_2.evaluator import TerminalBench2Evaluator
from autosaddler.v3.plugins.terminal_bench_2.evidence import TerminalBench2EvidenceBuilder
from autosaddler.v3.plugins.terminal_bench_2.harbor import HarborRunner, agent_wrapper_sha256, redact_agent_kwargs
from autosaddler.v3.plugins.terminal_bench_2.prompt_pack import (
    TerminalBench2PromptPack,
    terminal_bench_2_prompt_composition_entity,
)
from autosaddler.v3.plugins.terminal_bench_2.verification import TerminalBench2Verifier
from autosaddler.v3.prompting.assets import prompt_source_entities
from autosaddler.v3.storage.local import LocalRunStore

REQUIRED_CAPABILITIES = frozenset({"read_workspace", "edit_workspace", "run_commands", "load_skills"})


def build_terminal_bench_2_components(
    *,
    settings: Mapping[str, JsonValue],
    base_dir: Path,
    run_dir: Path,
    store: LocalRunStore,
    ledger: object,
) -> ScenarioComponents:
    del ledger
    resolved = TerminalBench2Settings.from_mapping(settings, base_dir=base_dir)
    train_cases, development_cases = resolved.load_cases()
    harness = GitHarnessSpace(
        source_repo=resolved.source_repo,
        base_revision=resolved.base_revision,
        store_root=run_dir / "candidates",
        worktree_root=run_dir / "worktrees",
        writable_paths=resolved.writable_paths,
        verifier=TerminalBench2Verifier(
            python_executable=resolved.python_executable,
            project_subdir=resolved.project_subdir,
            agent_import_paths=resolved.agent_import_paths,
        ),
    )
    evaluator = TerminalBench2Evaluator(
        harness_space=harness,
        runner=HarborRunner(
            harbor_executable=resolved.harbor_executable,
            dataset=resolved.dataset,
            model=resolved.model,
            api_base=resolved.api_base,
            api_version=resolved.api_version,
            auth_mode=resolved.auth_mode,
            api_key=resolved.api_key,
            azure_config_dir=resolved.azure_config_dir,
            azure_resource=resolved.azure_resource,
            token_helper_ttl_ms=resolved.token_helper_ttl_ms,
            agent_kwargs=resolved.agent_kwargs,
            agent_setup_timeout_multiplier=resolved.agent_setup_timeout_multiplier,
            delete_environment=resolved.delete_environment,
            task_timeout_seconds=resolved.task_timeout_seconds,
        ),
        project_subdir=resolved.project_subdir,
        agent_import_paths=resolved.agent_import_paths,
        model=resolved.model,
        train_max_concurrent=resolved.train_max_concurrent,
        development_max_concurrent=resolved.development_max_concurrent,
        infrastructure_retries=resolved.infrastructure_retries,
        rate_limit_backoff_seconds=resolved.rate_limit_backoff_seconds,
        rate_limit_backoff_jitter_seconds=resolved.rate_limit_backoff_jitter_seconds,
        evaluator_fingerprint=f"terminal_bench_2/v1:{resolved.execution_fingerprint}",
        artifact_root=run_dir,
    )
    prompt_pack = TerminalBench2PromptPack(
        store=store,
        project_subdir=resolved.project_subdir,
        writable_paths=resolved.writable_paths,
        agent_import_paths=resolved.agent_import_paths,
        terminus2_source=resolved.terminus2_source,
        python_executable=resolved.python_executable,
        train_case_ids=tuple(case.case_id for case in train_cases),
        patch_phase_mode=resolved.patch_phase_mode,
        capability_phase_max_iterations=resolved.capability_phase_max_iterations,
    )
    return ScenarioComponents(
        name="terminal_bench_2",
        version="1",
        harness_space=harness,
        evaluator=evaluator,
        evidence_builder=TerminalBench2EvidenceBuilder(
            store=store,
            task_oracle_source=resolved.task_oracle_source,
            harbor_task_cache=resolved.harbor_task_cache,
        ),
        prompt_pack=prompt_pack,
        train_cases=train_cases,
        development_cases=development_cases,
        required_capabilities=REQUIRED_CAPABILITIES,
        evaluation_repetitions=resolved.repetitions,
        resolved_entities=_resolved_entities(resolved, train_cases, development_cases),
        selection_session=True,
        task_agent_usage=True,
    )


def _resolved_entities(settings: TerminalBench2Settings, train_cases, development_cases):
    plugin_root = Path(__file__).parent
    return {
        **prompt_source_entities(plugin_root=plugin_root, plugin_name="terminal_bench_2"),
        "resolved/prompts/compositions.json": terminal_bench_2_prompt_composition_entity(),
        "resolved/sources/harness.json": {
            "type": "git",
            "source_repo": str(settings.source_repo),
            "base_revision": settings.base_revision,
            "project_subdir": settings.project_subdir.as_posix(),
            "agent_import_paths": list(settings.agent_import_paths),
            "execution_fingerprint": settings.execution_fingerprint,
        },
        "resolved/sources/dataset.json": {
            "type": "terminal_bench_2",
            "dataset": settings.dataset,
            "train_manifest": str(settings.train_manifest),
            "development_manifest": str(settings.development_manifest),
            "test_manifest": str(settings.test_manifest),
            "train": [{"case_id": case.case_id, **dict(case.payload)} for case in train_cases],
            "development": [{"case_id": case.case_id, **dict(case.payload)} for case in development_cases],
            "test": {"state": "opaque_to_optimizer", "case_count": settings.test_case_count},
        },
        "resolved/benchmark.json": {
            "dataset": settings.dataset,
            "harbor_version": harbor_version(settings.runtime_project_dir),
            "runtime_project_dir": str(settings.runtime_project_dir),
            "model": settings.model,
            "api_base": settings.api_base,
            "api_version": settings.api_version,
            "auth_mode": settings.auth_mode,
            "azure_resource": settings.azure_resource if settings.auth_mode == "azure_cli_helper" else None,
            "agent_kwargs": redact_agent_kwargs(settings.agent_kwargs),
            "agent_setup_timeout_multiplier": settings.agent_setup_timeout_multiplier,
            "delete_environment": settings.delete_environment,
            "task_timeout_seconds": settings.task_timeout_seconds,
            "repetitions": settings.repetitions,
            "train_max_concurrent": settings.train_max_concurrent,
            "development_max_concurrent": settings.development_max_concurrent,
            "infrastructure_retries": settings.infrastructure_retries,
            "rate_limit_backoff_seconds": settings.rate_limit_backoff_seconds,
            "rate_limit_backoff_jitter_seconds": settings.rate_limit_backoff_jitter_seconds,
            "task_oracle_source": str(settings.task_oracle_source) if settings.task_oracle_source else None,
            "harbor_task_cache": str(settings.harbor_task_cache),
            "agent_wrapper_sha256": agent_wrapper_sha256(),
        },
        "resolved/mutation_scope.json": {
            "project_subdir": settings.project_subdir.as_posix(),
            "writable_paths": [path.as_posix() for path in settings.writable_paths],
            "patch_phase_mode": settings.patch_phase_mode,
            "capability_phase_max_iterations": settings.capability_phase_max_iterations,
        },
    }
