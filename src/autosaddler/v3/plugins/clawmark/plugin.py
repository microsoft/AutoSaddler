"""The ClawMark benchmark plugin: OpenClaw source candidates evaluated on ClawMark tasks."""

from __future__ import annotations

import atexit
import os
import signal
import threading
from collections.abc import Mapping
from pathlib import Path

from autosaddler.v3.core.domain import JsonValue
from autosaddler.v3.core.ports import ScenarioComponents
from autosaddler.v3.harness.git import GitHarnessSpace
from autosaddler.v3.plugins.clawmark.build import OpenClawSourceBuilder
from autosaddler.v3.plugins.clawmark.config import ClawMarkSettings
from autosaddler.v3.plugins.clawmark.evaluator import ClawMarkEvaluator
from autosaddler.v3.plugins.clawmark.evidence import ClawMarkEvidenceBuilder
from autosaddler.v3.plugins.clawmark.prompt_pack import ClawMarkPromptPack, clawmark_prompt_composition_entity
from autosaddler.v3.plugins.clawmark.routing import ClawOptRouter
from autosaddler.v3.plugins.clawmark.runner import ClawMarkRunner
from autosaddler.v3.plugins.clawmark.verification import ClawMarkVerifier
from autosaddler.v3.prompting.assets import prompt_source_entities
from autosaddler.v3.storage.local import LocalRunStore

REQUIRED_CAPABILITIES = frozenset({"read_workspace", "edit_workspace", "run_commands", "load_skills"})


def build_clawmark_components(
    *,
    settings: Mapping[str, JsonValue],
    base_dir: Path,
    run_dir: Path,
    store: LocalRunStore,
    ledger: object,
) -> ScenarioComponents:
    del ledger
    resolved = ClawMarkSettings.from_mapping(settings, base_dir=base_dir)
    train_cases, development_cases = resolved.load_cases()
    builder = OpenClawSourceBuilder(
        cache_dir=run_dir / "build_cache",
        build_command=resolved.build_command,
        source_paths=resolved.build_source_paths,
        install_path=resolved.openclaw_install_path,
        build_timeout_seconds=resolved.build_timeout_seconds,
    )
    harness = GitHarnessSpace(
        source_repo=resolved.source_repo,
        base_revision=resolved.base_revision,
        store_root=run_dir / "candidates",
        worktree_root=run_dir / "worktrees",
        writable_paths=resolved.writable_paths,
        forbidden_paths=resolved.forbidden_paths,
        verifier=ClawMarkVerifier(
            builder=builder,
            openclaw_config_path=resolved.openclaw_config_path,
            config_validation_image=resolved.config_validation_image,
            scratch_root=run_dir / "worktrees",
        ),
    )
    router = None
    if resolved.routing is not None:
        router = ClawOptRouter(resolved.routing, workers=resolved.max_workers, root=run_dir / "router")
        # The sidecar may also serve the optimizer's sessions, which can run before any evaluation on resume.
        router.start()
        atexit.register(router.stop)
        _stop_on_termination(router)
    evaluator = ClawMarkEvaluator(
        harness_space=harness,
        runner=ClawMarkRunner(
            clawmark_repo=resolved.clawmark_repo,
            clawmark_command=resolved.clawmark_command,
            model_inputs=resolved.model_inputs,
            max_stages=resolved.max_stages,
            scenario_timeout_seconds=resolved.scenario_timeout_seconds,
            timeout_is_task_failure=resolved.timeout_is_task_failure,
        ),
        builder=builder,
        base_compose=resolved.compose_file,
        clawmark_repo=resolved.clawmark_repo,
        openclaw_config_path=resolved.openclaw_config_path,
        model=resolved.routing.served_model_id if resolved.routing is not None else resolved.model,
        api_format=resolved.api_format,
        router=router,
        train_max_concurrent=resolved.train_max_concurrent,
        development_max_concurrent=resolved.development_max_concurrent,
        infrastructure_retries=resolved.infrastructure_retries,
        rate_limit_backoff_seconds=resolved.rate_limit_backoff_seconds,
        rate_limit_backoff_jitter_seconds=resolved.rate_limit_backoff_jitter_seconds,
        evaluator_fingerprint=f"clawmark/v1:{resolved.execution_fingerprint}",
        artifact_root=run_dir,
    )
    prompt_pack = ClawMarkPromptPack(
        store=store,
        writable_paths=resolved.writable_paths,
        forbidden_paths=resolved.forbidden_paths,
        openclaw_config_path=resolved.openclaw_config_path,
        build_command=resolved.build_command,
        train_case_ids=tuple(case.case_id for case in train_cases),
        patch_phase_mode=resolved.patch_phase_mode,
        capability_phase_max_iterations=resolved.capability_phase_max_iterations,
    )
    return ScenarioComponents(
        name="clawmark",
        version="1",
        harness_space=harness,
        evaluator=evaluator,
        evidence_builder=ClawMarkEvidenceBuilder(store=store),
        prompt_pack=prompt_pack,
        train_cases=train_cases,
        development_cases=development_cases,
        required_capabilities=REQUIRED_CAPABILITIES,
        evaluation_repetitions=resolved.repetitions,
        resolved_entities=_resolved_entities(resolved, train_cases, development_cases),
        # Per-task model usage comes from the capture proxies' traces.
        task_agent_usage=resolved.routing is not None,
    )


def _stop_on_termination(router: ClawOptRouter) -> None:
    """Stop the router's proxies and sidecar when the run is terminated (SIGTERM and SIGHUP skip ``atexit``)."""
    if threading.current_thread() is not threading.main_thread():
        return
    for signum in (signal.SIGTERM, signal.SIGHUP):
        previous = signal.getsignal(signum)

        def handler(number, frame, previous=previous) -> None:
            router.stop()
            if callable(previous):
                previous(number, frame)
            else:
                signal.signal(number, signal.SIG_DFL)
                os.kill(os.getpid(), number)

        signal.signal(signum, handler)


def _resolved_entities(settings: ClawMarkSettings, train_cases, development_cases):
    return {
        **prompt_source_entities(plugin_root=Path(__file__).parent, plugin_name="clawmark"),
        "resolved/prompts/compositions.json": clawmark_prompt_composition_entity(),
        "resolved/sources/harness.json": {
            "type": "git",
            "source_repo": str(settings.source_repo),
            "base_revision": settings.base_revision,
            "openclaw_config": settings.openclaw_config_path.as_posix(),
            "build_command": settings.build_command,
            "build_source_paths": list(settings.build_source_paths),
            "execution_fingerprint": settings.execution_fingerprint,
        },
        "resolved/sources/dataset.json": {
            "type": "clawmark",
            "clawmark_repo": str(settings.clawmark_repo),
            "train_manifest": str(settings.train_manifest),
            "development_manifest": str(settings.development_manifest),
            "test_manifest": str(settings.test_manifest),
            "train": [{"case_id": case.case_id, **dict(case.payload)} for case in train_cases],
            "development": [{"case_id": case.case_id, **dict(case.payload)} for case in development_cases],
            "test": {"state": "opaque_to_optimizer", "case_count": settings.test_case_count},
        },
        "resolved/benchmark.json": {
            "model": settings.model,
            "api_format": settings.api_format,
            "model_inputs": list(settings.model_inputs),
            "max_stages": settings.max_stages,
            "scenario_timeout_seconds": settings.scenario_timeout_seconds,
            "timeout_is_task_failure": settings.timeout_is_task_failure,
            "repetitions": settings.repetitions,
            "train_max_concurrent": settings.train_max_concurrent,
            "development_max_concurrent": settings.development_max_concurrent,
            "infrastructure_retries": settings.infrastructure_retries,
            "rate_limit_backoff_seconds": settings.rate_limit_backoff_seconds,
            "rate_limit_backoff_jitter_seconds": settings.rate_limit_backoff_jitter_seconds,
            "compose_file": str(settings.compose_file),
            "routing": settings.routing.describe() if settings.routing is not None else None,
        },
        "resolved/mutation_scope.json": {
            "writable_paths": [path.as_posix() for path in settings.writable_paths],
            "forbidden_paths": [path.as_posix() for path in settings.forbidden_paths],
            "patch_phase_mode": settings.patch_phase_mode,
            "capability_phase_max_iterations": settings.capability_phase_max_iterations,
            "config_validation_image": settings.config_validation_image,
        },
    }
