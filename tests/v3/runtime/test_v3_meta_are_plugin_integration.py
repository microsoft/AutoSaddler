from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml

from autosaddler.v3.config.registry import build_runtime, default_registry
from autosaddler.v3.core.domain import Cost, JsonValue, canonical_json, sha256_digest
from autosaddler.v3.plugins.meta_are.runner import MetaARERunResult
from autosaddler.v3.prompting.models import SessionRequest, SessionResult


class ScriptedMetaAREProvider:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def run(self, request: SessionRequest) -> SessionResult:
        self.calls.append(request.spec.kind)
        context = json.loads(request.spec.workspace_files[".autosaddler/session_context.json"])
        if request.spec.kind == "evolve":
            output: Mapping[str, JsonValue] = {
                "schema_version": "autosaddler-meta-are-evolution/v1",
                "parent_ids": [context["candidate_ids"][0]],
                "component_sources": {},
                "rationale": "Use the seed candidate.",
            }
        elif request.spec.kind == "diagnose_patch":
            (request.workspace / "hook.json").write_text(
                json.dumps(
                    {
                        "hooks": {
                            "PreToolUse": [
                                {
                                    "matcher": ".*",
                                    "hooks": [
                                        {
                                            "type": "reminder",
                                            "reminder": "Enable the fixture capability.",
                                        }
                                    ],
                                }
                            ]
                        }
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            output = {
                "schema_version": "autosaddler-meta-are-diagnosis/v1",
                "intent": "Enable the fixture capability.",
                "diagnosis": "The training trace shows the capability is disabled.",
                "expected_effect": "The matched case should pass.",
                "changed_paths": ["hook.json"],
            }
        elif request.spec.kind == "reflect":
            output = {
                "schema_version": "autosaddler-meta-are-reflection/v1",
                "lessons": [
                    {
                        "scope": "component",
                        "statement": "Enable the capability identified by training evidence.",
                        "evidence_case_ids": context["train_case_ids"],
                    }
                ],
            }
        else:
            raise AssertionError(request.spec.kind)
        return SessionResult(
            status="completed",
            structured_output=output,
            raw_response=canonical_json(output),
            tool_calls=(),
            usage=(),
            cost=Cost(sessions=1),
        )


class ScriptedMetaARERunner:
    def __init__(
        self,
        *,
        invalid_attempts: int = 0,
        missing_attempts: int = 0,
        first_attempt_missing_case_ids: tuple[str, ...] = (),
        first_attempt_missing_keys: tuple[tuple[str, int], ...] = (),
        cached_input_tokens: int | None = None,
    ) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []
        # (repetitions, max_concurrent) of every launched run; a single-key retry runs one repetition at concurrency 1.
        self.execution_settings: list[tuple[int, int | None]] = []
        self.cached_input_tokens = cached_input_tokens
        self.invalid_attempts = invalid_attempts
        self.missing_attempts = missing_attempts
        self.first_attempt_missing_case_ids = frozenset(first_attempt_missing_case_ids)
        self.first_attempt_missing_keys = frozenset(first_attempt_missing_keys)

    def run(self, *, materialized, cases, repetitions, attempt_dir, max_concurrent=None) -> MetaARERunResult:
        try:
            hook_config = json.loads((materialized.root / "hook.json").read_text(encoding="utf-8"))
            enabled = bool(hook_config.get("hooks", {}).get("PreToolUse", []))
            output_dir = attempt_dir / "output"
            hf_dir = output_dir / "hf"
            lite_dir = output_dir / "lite"
            raw_results = output_dir / "output.jsonl"
            stdout = attempt_dir / "stdout.log"
            stderr = attempt_dir / "stderr.log"
            if raw_results.is_file():
                return MetaARERunResult(
                    raw_results=raw_results,
                    hf_trace_dir=hf_dir,
                    lite_trace_dir=lite_dir,
                )
            hf_dir.mkdir(parents=True)
            lite_dir.mkdir(parents=True)
            invalid = len(self.calls) < self.invalid_attempts
            missing = len(self.calls) < self.missing_attempts
            rows = []
            for case in cases:
                for repetition in range(repetitions):
                    if (
                        missing
                        or (not self.calls and case.case_id in self.first_attempt_missing_case_ids)
                        or (not self.calls and (case.case_id, repetition) in self.first_attempt_missing_keys)
                    ):
                        continue
                    run_number = repetition + 1
                    rows.append(
                        {
                            "task_id": case.case_id,
                            "score": 1.0 if enabled else 0.0,
                            "metadata": {
                                "scenario_id": case.case_id,
                                "run_number": run_number,
                                "status": "success" if enabled and not invalid else "failed",
                                "has_exception": invalid,
                                "rationale": "capability enabled" if enabled else "capability disabled",
                            },
                        }
                    )
                    (hf_dir / f"{case.case_id}-{run_number}.json").write_text(
                        json.dumps(
                            {
                                "metadata": {
                                    "definition": {
                                        "scenario_id": case.case_id,
                                        "run_number": run_number,
                                        "has_exception": invalid,
                                    },
                                    "annotation": {"validation_decision": "Valid" if enabled else "Invalid"},
                                },
                                "events": [],
                                "completed_events": [],
                            }
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    (lite_dir / f"{case.case_id}-{run_number}.json").write_text(
                        json.dumps(
                            {
                                "scenario_id": case.case_id,
                                "run_number": run_number,
                                "model_id": "task-model",
                                "validation_rationale": ("capability enabled" if enabled else "capability disabled"),
                                "per_agent_interaction_histories": {
                                    "default": [
                                        {"role": "user", "content": "Use the fixture capability"},
                                        {"role": "assistant", "content": str(enabled)},
                                    ]
                                },
                                "per_agent_llm_usage_stats": {
                                    "default": {
                                        "total_llm_calls": 1,
                                        "prompt_tokens": [7],
                                        "completion_tokens": [3],
                                        "total_tokens": [10],
                                        "reasoning_tokens": [1],
                                        "completion_duration": [0.1],
                                        **(
                                            {}
                                            if self.cached_input_tokens is None
                                            else {"cached_input_tokens": [self.cached_input_tokens]}
                                        ),
                                    }
                                },
                            }
                        )
                        + "\n",
                        encoding="utf-8",
                    )
            raw_results.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            (attempt_dir / "completion.json").write_text(
                '{"returncode":0}\n',
                encoding="utf-8",
            )
            stdout.write_text("fixture benchmark complete\n", encoding="utf-8")
            stderr.write_text("", encoding="utf-8")
            self.calls.append((materialized.candidate_id, tuple(case.case_id for case in cases)))
            self.execution_settings.append((repetitions, max_concurrent))
            return MetaARERunResult(
                raw_results=raw_results,
                hf_trace_dir=hf_dir,
                lite_trace_dir=lite_dir,
            )
        finally:
            materialized.release()


class InterruptMetaAREBoundary:
    def __init__(self, boundary: str) -> None:
        self.boundary = boundary
        self.triggered = False

    def __call__(self, event) -> None:
        if self.boundary == "benchmark_started":
            matches = event.event_type == "EvaluationAttemptStarted"
        elif self.boundary == "benchmark_observation":
            matches = event.event_type == "EvaluationAttemptCompleted"
        elif self.boundary == "benchmark_usage":
            usage = event.payload.get("usage")
            matches = (
                event.event_type == "ModelUsageObserved"
                and isinstance(usage, Mapping)
                and usage.get("role") == "task_agent"
            )
        elif self.boundary == "provider_delta":
            matches = event.event_type == "SessionCompleted" and str(
                event.payload.get("logical_operation_id", "")
            ).endswith(":diagnose-patch")
        elif self.boundary == "candidate_finalized":
            matches = event.event_type == "CandidateFinalized"
        else:
            raise AssertionError(self.boundary)
        if matches:
            self.triggered = True
            raise RuntimeError(f"interrupt after {self.boundary}")


class CountingVerifier:
    def __init__(self, delegate, calls: list[str]) -> None:
        self.delegate = delegate
        self.calls = calls

    def __call__(self, context):
        self.calls.append(context.patch_label)
        return self.delegate(context)


def test_meta_are_is_registered_with_epoch_shuffled_policy() -> None:
    registry = default_registry()

    assert "meta_are" in registry.scenarios
    assert "epoch_shuffled" in registry.task_selection


def test_registry_rejects_provider_without_meta_are_capabilities(tmp_path: Path) -> None:
    config_path = _write_integration_fixture(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["provider"] = {
        "type": "fake",
        "capabilities": ["read_workspace"],
        "settings": {},
    }
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="edit_workspace|run_commands|load_skills"):
        build_runtime(config_path, run_id="missing-capabilities")


def test_meta_are_package_data_includes_prompt_and_skill_assets() -> None:
    root = Path(__file__).parents[3] / "src/autosaddler/v3/plugins/meta_are"
    methodology = Path(__file__).parents[3] / "src/autosaddler/v3/prompting/methodology"
    expected = {
        root / "SYSTEM.md",
        root / "prompts/evolve.md",
        root / "prompts/diagnose_patch.md",
        root / "prompts/reflect.md",
        root / "skills/capability-patch/SKILL.md",
        root / "skills/steering-patch/SKILL.md",
        root / "skills/patch-verification/SKILL.md",
        methodology / "system/optimizer-invariants.md",
        methodology / "prompts/evolve-method.md",
        methodology / "prompts/diagnose-method.md",
        methodology / "prompts/reflect-method.md",
        methodology / "skills/history-analysis/SKILL.md",
        methodology / "skills/causal-diagnosis/SKILL.md",
        methodology / "skills/verification-baseline/SKILL.md",
    }

    assert all(path.is_file() for path in expected)


def test_configured_meta_are_runs_full_engine_and_resumes_without_paid_work(
    tmp_path: Path,
) -> None:
    config_path = _write_integration_fixture(tmp_path)
    provider = ScriptedMetaAREProvider()
    runner = ScriptedMetaARERunner()
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: provider

    runtime = build_runtime(config_path, run_id="meta-are-integration", registry=registry)
    runtime.scenario.evaluator.runner = runner
    dataset_source = runtime.store.read_json("resolved/sources/dataset.json")
    prompt_assets = runtime.store.read_json("resolved/prompts/assets.json")
    prompt_compositions = runtime.store.read_json("resolved/prompts/compositions.json")
    assert prompt_assets["plugin"] == "meta_are"
    assert set(prompt_compositions["compositions"]) == {
        "evolve",
        "diagnose_patch.capability",
        "diagnose_patch.steering",
        "reflect",
    }
    assert any(asset["source"] == "shared/system/optimizer-invariants.md" for asset in prompt_assets["assets"])
    # The curriculum contracts are recorded only by ActiveSaddler runs, under resolved/prompts/curriculum/.
    assert not any("curriculum" in asset["source"] for asset in prompt_assets["assets"])
    assert not (runtime.store.run_dir / "resolved/prompts/curriculum").exists()
    assert dataset_source["source_revision"] == "b" * 40
    assert dataset_source["source_descriptor"].endswith(".autosaddler-gaia2-source.json")
    assert dataset_source["content_digest"].startswith("sha256:")
    assert dataset_source["test"] == {
        "state": "opaque_to_optimizer",
        "manifest_opened": True,
        "payloads_opened": False,
        "case_count": 1,
    }
    result = runtime.orchestrator.run()

    assert result.development_score == 1.0
    assert provider.calls == ["evolve", "diagnose_patch", "reflect"]
    assert len(runner.calls) == 4
    assert len(runtime.store.events_of_type("EvaluationAttemptStarted")) == 4
    assert len(runtime.store.events_of_type("CandidateFinalized")) == 1
    assert len(runtime.store.events_of_type("AcceptanceDecided")) == 1
    assert len(runtime.store.events_of_type("DevelopmentGateDecided")) == 1
    assert len(runtime.store.events_of_type("DeferredWorkCompleted")) == 1
    assert len(runtime.store.events_of_type("ModelUsageObserved")) == 4
    metrics = runtime.store.read_json("metrics-summary.json")
    assert metrics["model_usage_by_role"]["task_agent"]["model_calls"] == 4
    assert metrics["model_usage_by_role"]["task_agent"]["total_tokens"] == 40
    development = [
        event.payload["evaluation"]
        for event in runtime.store.events_of_type("EvaluationCompleted")
        if event.payload["evaluation"]["split"] == "development"
    ]
    assert all(item["artifact_dir"]["uri"].startswith("quarantine/dev/") for item in development)
    evidence = next((runtime.store.run_dir / "evidence").glob("*/evidence.json"))
    assert json.loads(evidence.read_text(encoding="utf-8"))["case_records"][0]["per_repetition"][0]["interactions"]

    resumed = build_runtime(config_path, run_id="meta-are-integration", registry=registry)
    assert resumed.store.read_json("resolved/prompts/compositions.json") == prompt_compositions
    resumed.scenario.evaluator.runner = runner
    resumed_result = resumed.orchestrator.run()

    assert resumed_result == result
    assert provider.calls == ["evolve", "diagnose_patch", "reflect"]
    assert len(runner.calls) == 4


@pytest.mark.parametrize(
    "boundary",
    [
        "benchmark_usage",
        "benchmark_observation",
        "provider_delta",
        "candidate_finalized",
    ],
)
def test_meta_are_resume_boundaries_do_not_duplicate_paid_work(
    tmp_path: Path,
    boundary: str,
) -> None:
    config_path = _write_integration_fixture(tmp_path)
    provider = ScriptedMetaAREProvider()
    runner = ScriptedMetaARERunner()
    verifier_calls: list[str] = []
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: provider
    interruption = InterruptMetaAREBoundary(boundary)

    interrupted = build_runtime(config_path, run_id="meta-are-fault", registry=registry)
    interrupted.scenario.evaluator.runner = runner
    interrupted.store.transition_hook = interruption
    interrupted.scenario.harness_space.verifier = CountingVerifier(
        interrupted.scenario.harness_space.verifier,
        verifier_calls,
    )
    with pytest.raises(RuntimeError, match=f"interrupt after {boundary}"):
        interrupted.orchestrator.run()
    assert interruption.triggered

    resumed = build_runtime(config_path, run_id="meta-are-fault", registry=registry)
    resumed.scenario.evaluator.runner = runner
    resumed.scenario.harness_space.verifier = CountingVerifier(
        resumed.scenario.harness_space.verifier,
        verifier_calls,
    )
    result = resumed.orchestrator.run()

    assert result.development_score == 1.0
    assert provider.calls == ["evolve", "diagnose_patch", "reflect"]
    assert len(runner.calls) == 4
    assert verifier_calls == ["capability"]
    assert len(resumed.store.events_of_type("EvaluationAttemptStarted")) == 4
    assert len(resumed.store.events_of_type("ModelUsageObserved")) == 4
    assert len(resumed.store.events_of_type("SessionCompleted")) == 3
    assert len(resumed.store.events_of_type("CandidateFinalized")) == 1
    assert (resumed.store.run_dir / "result.json").is_file()


def test_meta_are_starts_attempt_before_launch_and_resumes_interrupted_start(
    tmp_path: Path,
) -> None:
    config_path = _write_integration_fixture(tmp_path)
    provider = ScriptedMetaAREProvider()
    runner = ScriptedMetaARERunner()
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: provider
    interruption = InterruptMetaAREBoundary("benchmark_started")

    interrupted = build_runtime(config_path, run_id="meta-are-prestart", registry=registry)
    interrupted.scenario.evaluator.runner = runner
    interrupted.store.transition_hook = interruption
    with pytest.raises(RuntimeError, match="interrupt after benchmark_started"):
        interrupted.orchestrator.run()

    assert runner.calls == []
    assert len(interrupted.store.events_of_type("EvaluationAttemptStarted")) == 1

    resumed = build_runtime(config_path, run_id="meta-are-prestart", registry=registry)
    resumed.scenario.evaluator.runner = runner
    result = resumed.orchestrator.run()

    assert result.development_score == 1.0
    assert len(runner.calls) == 4
    assert len(resumed.store.events_of_type("EvaluationAttemptStarted")) == 5
    assert any(
        event.payload["error_kind"] == "interrupted"
        for event in resumed.store.events_of_type("EvaluationAttemptFailed")
    )


def test_meta_are_records_task_agent_usage_and_wires_timeout_without_complete_usage(tmp_path: Path) -> None:
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: ScriptedMetaAREProvider()
    (tmp_path / "default").mkdir()
    (tmp_path / "retried").mkdir()

    default = build_runtime(_write_integration_fixture(tmp_path / "default"), run_id="default", registry=registry)
    assert default.scenario.task_agent_usage
    assert default.scenario.evaluator.normalizer.timeout_without_complete_usage == "task_failure"

    config_path = _write_integration_fixture(tmp_path / "retried")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["scenario"]["settings"]["timeout_without_complete_usage"] = "execution_error"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    retried = build_runtime(config_path, run_id="retried", registry=registry)
    assert retried.scenario.evaluator.normalizer.timeout_without_complete_usage == "execution_error"


def test_meta_are_retries_invalid_benchmark_keys_and_recovers(tmp_path: Path) -> None:
    config_path = _write_integration_fixture(tmp_path, infrastructure_retries=1)
    provider = ScriptedMetaAREProvider()
    runner = ScriptedMetaARERunner(invalid_attempts=1)
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: provider

    runtime = build_runtime(config_path, run_id="meta-are-retry", registry=registry)
    runtime.scenario.evaluator.runner = runner
    result = runtime.orchestrator.run()

    assert result.development_score == 1.0
    assert len(runner.calls) == 5
    assert len(runtime.store.events_of_type("EvaluationAttemptStarted")) == 5
    assert len(runtime.store.events_of_type("ModelUsageObserved")) == 5
    seed_attempts = [
        event.payload["observation"]
        for event in runtime.store.events_of_type("EvaluationAttemptCompleted")
        if event.payload["case_id"] == "dev-a"
        and event.payload["candidate_id"] == runtime.orchestrator._state().accepted_candidate_ids[0]
    ]
    assert [item["disposition"] for item in seed_attempts] == ["execution_error", "task_failure"]


def test_meta_are_fails_when_invalid_benchmark_keys_exhaust_retries(tmp_path: Path) -> None:
    config_path = _write_integration_fixture(tmp_path, infrastructure_retries=1)
    provider = ScriptedMetaAREProvider()
    runner = ScriptedMetaARERunner(invalid_attempts=2)
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: provider

    runtime = build_runtime(config_path, run_id="meta-are-retry-exhausted", registry=registry)
    runtime.scenario.evaluator.runner = runner
    with pytest.raises(RuntimeError, match="invalid keys|bounded retries"):
        runtime.orchestrator.run()

    assert len(runner.calls) == 2
    assert provider.calls == []
    assert len(runtime.store.events_of_type("EvaluationAttemptStarted")) == 2


def test_meta_are_retries_incomplete_result_coverage_and_recovers(tmp_path: Path) -> None:
    config_path = _write_integration_fixture(tmp_path, infrastructure_retries=1)
    provider = ScriptedMetaAREProvider()
    runner = ScriptedMetaARERunner(missing_attempts=1)
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: provider

    runtime = build_runtime(config_path, run_id="meta-are-missing", registry=registry)
    runtime.scenario.evaluator.runner = runner
    result = runtime.orchestrator.run()

    assert result.development_score == 1.0
    assert len(runner.calls) == 5
    assert len(runtime.store.events_of_type("EvaluationAttemptStarted")) == 5
    assert any(
        event.payload["error_kind"] == "incomplete_result"
        for event in runtime.store.events_of_type("EvaluationAttemptFailed")
    )


def test_meta_are_preserves_partial_batch_results_and_retries_only_missing_case(
    tmp_path: Path,
) -> None:
    config_path = _write_integration_fixture(
        tmp_path,
        infrastructure_retries=1,
        development_case_ids=("dev-a", "dev-b", "dev-c"),
    )
    provider = ScriptedMetaAREProvider()
    runner = ScriptedMetaARERunner(first_attempt_missing_case_ids=("dev-c",))
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: provider

    runtime = build_runtime(config_path, run_id="meta-are-partial", registry=registry)
    runtime.scenario.evaluator.runner = runner
    result = runtime.orchestrator.run()

    assert result.development_score == 1.0
    assert runner.calls[0][1] == ("dev-a", "dev-b", "dev-c")
    assert runner.calls[1][1] == ("dev-c",)
    seed_candidate_id = runtime.orchestrator._state().accepted_candidate_ids[0]
    seed_starts = [
        event
        for event in runtime.store.events_of_type("EvaluationAttemptStarted")
        if event.payload["candidate_id"] == seed_candidate_id
        and event.payload["case_id"] in {"dev-a", "dev-b", "dev-c"}
    ]
    assert [event.payload["case_id"] for event in seed_starts] == [
        "dev-a",
        "dev-b",
        "dev-c",
        "dev-c",
    ]
    seed_completed = [
        event
        for event in runtime.store.events_of_type("EvaluationAttemptCompleted")
        if event.payload["candidate_id"] == seed_candidate_id
        and event.payload["case_id"] in {"dev-a", "dev-b", "dev-c"}
    ]
    assert [event.payload["case_id"] for event in seed_completed] == [
        "dev-a",
        "dev-b",
        "dev-c",
    ]


def test_meta_are_records_every_repetition_rerun_for_partial_coverage(tmp_path: Path) -> None:
    config_path = _write_integration_fixture(
        tmp_path,
        infrastructure_retries=1,
        repetitions=2,
    )
    provider = ScriptedMetaAREProvider()
    runner = ScriptedMetaARERunner(first_attempt_missing_keys=(("dev-a", 1),))
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: provider

    runtime = build_runtime(config_path, run_id="meta-are-partial-repetition", registry=registry)
    runtime.scenario.evaluator.runner = runner
    runtime.orchestrator.run()

    seed_candidate_id = runtime.orchestrator._state().accepted_candidate_ids[0]
    seed_starts = [
        event
        for event in runtime.store.events_of_type("EvaluationAttemptStarted")
        if event.payload["candidate_id"] == seed_candidate_id and event.payload["case_id"] == "dev-a"
    ]
    assert [(event.payload["repetition"], event.payload["attempt_number"]) for event in seed_starts] == [
        (0, 1),
        (1, 1),
        (0, 2),
        (1, 2),
    ]
    seed_usage = [
        event
        for event in runtime.store.events_of_type("ModelUsageObserved")
        if event.payload.get("candidate_id") == seed_candidate_id and event.payload.get("case_id") == "dev-a"
    ]
    assert [(event.payload["repetition"], event.payload["attempt_number"]) for event in seed_usage] == [
        (0, 1),
        (0, 2),
        (1, 2),
    ]


def test_meta_are_durable_batch_resume_does_not_recount_completed_repetition(tmp_path: Path) -> None:
    config_path = _write_integration_fixture(tmp_path, repetitions=2)
    provider = ScriptedMetaAREProvider()
    runner = ScriptedMetaARERunner()
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: provider

    interrupted = build_runtime(config_path, run_id="meta-are-repetition-resume", registry=registry)
    interrupted.scenario.evaluator.runner = runner

    def interrupt_after_first_observation(event) -> None:
        if event.event_type == "EvaluationAttemptCompleted":
            raise RuntimeError("interrupt after first repetition")

    interrupted.store.transition_hook = interrupt_after_first_observation
    with pytest.raises(RuntimeError, match="interrupt after first repetition"):
        interrupted.orchestrator.run()

    resumed = build_runtime(config_path, run_id="meta-are-repetition-resume", registry=registry)
    resumed.scenario.evaluator.runner = runner
    resumed.orchestrator.run()

    seed_candidate_id = resumed.store.events_of_type("RunStarted")[0].payload["seed_candidate"]["candidate_id"]
    seed_dev_starts = [
        event
        for event in resumed.store.events_of_type("EvaluationAttemptStarted")
        if event.payload["candidate_id"] == seed_candidate_id and event.payload["case_id"] == "dev-a"
    ]
    seed_dev_usage = [
        event
        for event in resumed.store.events_of_type("ModelUsageObserved")
        if event.payload.get("candidate_id") == seed_candidate_id and event.payload.get("case_id") == "dev-a"
    ]
    assert [(event.payload["repetition"], event.payload["attempt_number"]) for event in seed_dev_starts] == [
        (0, 1),
        (1, 1),
    ]
    assert [(event.payload["repetition"], event.payload["attempt_number"]) for event in seed_dev_usage] == [
        (0, 1),
        (1, 1),
    ]


def test_meta_are_fails_when_incomplete_result_coverage_exhausts_retries(
    tmp_path: Path,
) -> None:
    config_path = _write_integration_fixture(tmp_path, infrastructure_retries=1)
    provider = ScriptedMetaAREProvider()
    runner = ScriptedMetaARERunner(missing_attempts=2)
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: provider

    runtime = build_runtime(config_path, run_id="meta-are-missing-exhausted", registry=registry)
    runtime.scenario.evaluator.runner = runner
    with pytest.raises(RuntimeError, match="incomplete|bounded retries"):
        runtime.orchestrator.run()

    assert len(runner.calls) == 2
    assert provider.calls == []
    assert len(runtime.store.events_of_type("EvaluationAttemptStarted")) == 2


def _activesaddler_config(config_path: Path) -> Path:
    """The integration fixture with ActiveSaddler."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["method"] = {
        "type": "activesaddler",
        "settings": {
            "softmax_temperature": 0.15,
            "min_prob": 0.0,
            "ema_eta": 0.9,
            "pattern_extraction_timeout_seconds": 30,
            "arm_scoring_timeout_seconds": 30,
        },
    }
    config["optimization"]["task_selection"] = {"type": "epoch_shuffled", "batch_size": 1, "seed": 0}
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


def test_meta_are_uses_its_activesaddler_variant_only_for_activesaddler(tmp_path: Path) -> None:
    """ActiveSaddler's Meta-ARE runs get the research curriculum contracts through the plugin's variant."""
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: ScriptedMetaAREProvider()

    (tmp_path / "default").mkdir()
    (tmp_path / "active").mkdir()
    default = build_runtime(_write_integration_fixture(tmp_path / "default"), run_id="default", registry=registry)
    assert default.scenario.method is None and default.scenario.method_variant is not None
    assert not (default.store.run_dir / "resolved/prompts/curriculum").exists()

    config_path = _activesaddler_config(_write_integration_fixture(tmp_path / "active"))
    active = build_runtime(config_path, run_id="active", registry=registry)
    assert active.scenario.method == "activesaddler"
    # The variant renders the curriculum sessions; the method's prompt overlay does not wrap it again.
    assert active.orchestrator.scenario.prompt_pack is active.scenario.prompt_pack
    assert active.scenario.prompt_pack.contracts["decide_arm"].schema_version == "autosaddler-meta-are-arm-decision/v1"
    curriculum = json.loads((active.store.run_dir / "resolved/prompts/curriculum/assets.json").read_text())
    assert {
        f"plugins/meta_are/curriculum/prompts/{kind}.md" for kind in ("decide_arm", "extract_patterns", "score_arms")
    } <= {item["source"] for item in curriculum["assets"]}
    compositions = json.loads((active.store.run_dir / "resolved/prompts/curriculum/compositions.json").read_text())
    assert {"decide_arm", "extract_patterns", "score_arms", "reflect.curriculum"} <= set(compositions["compositions"])
    # The plugin's own prompt provenance is that of every other method.
    for name in ("resolved/prompts/assets.json", "resolved/prompts/compositions.json"):
        assert (active.store.run_dir / name).read_text() == (default.store.run_dir / name).read_text()


def _paretosaddler_config(config_path: Path) -> Path:
    """The integration fixture with ParetoSaddler and the research branch's mutation scope."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["method"] = {"type": "paretosaddler"}
    settings = config["scenario"]["settings"]
    settings["writable_paths"][3] = "are/simulation/apps"
    settings["timeout_without_complete_usage"] = "execution_error"
    config["optimization"].update(
        {
            "objective": {
                "type": "score_and_cost",
                "settings": {
                    "pricing": {
                        "input_usd_per_million": 5.0,
                        "cached_input_usd_per_million": 0.5,
                        "output_usd_per_million": 30.0,
                    }
                },
            },
            "gate": {"type": "pareto_screen"},
            "final_selection": {"type": "pareto", "settings": {"mode": "pareto"}},
        }
    )
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


def test_meta_are_uses_its_paretosaddler_variant_only_for_paretosaddler(tmp_path: Path) -> None:
    """ParetoSaddler runs get the research branch's Meta-ARE behaviour; other methods keep the plugin unchanged."""
    pytest.importorskip("numpy")
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: ScriptedMetaAREProvider()

    (tmp_path / "default").mkdir()
    (tmp_path / "pareto").mkdir()
    default = build_runtime(_write_integration_fixture(tmp_path / "default"), run_id="default", registry=registry)
    assert default.scenario.method is None
    assert default.scenario.method_variant is not None
    assert not default.scenario.evaluator.single_key_retries
    assert not default.scenario.evaluator.normalizer.cached_input_summary
    assert default.scenario.prompt_pack.pareto is None
    assert default.scenario.evidence_builder.pareto is None
    default_sources = json.loads((default.store.run_dir / "resolved/prompts/assets.json").read_text())["assets"]
    assert not [item for item in default_sources if "pareto" in item["source"]]
    compositions = json.loads((default.store.run_dir / "resolved/prompts/compositions.json").read_text())
    assert sorted(compositions["compositions"]) == [
        "diagnose_patch.capability",
        "diagnose_patch.steering",
        "evolve",
        "reflect",
    ]

    config_path = _paretosaddler_config(_write_integration_fixture(tmp_path / "pareto"))
    pareto = build_runtime(config_path, run_id="pareto", registry=registry)
    assert pareto.scenario.method == "paretosaddler"
    assert pareto.scenario.evaluator.single_key_retries
    assert pareto.scenario.evaluator.normalizer.cached_input_summary
    assert pareto.scenario.evaluator.normalizer.timeout_without_complete_usage == "execution_error"
    assert pareto.scenario.prompt_pack.pareto is pareto.recipe.method_support
    assert pareto.scenario.evidence_builder.pareto is pareto.recipe.method_support
    assert pareto.scenario.evidence_builder.repetitions == 1
    # The Meta-ARE variant renders the method's sessions; the generic prompt overlay does not wrap it.
    assert pareto.orchestrator.scenario.prompt_pack is pareto.scenario.prompt_pack
    sources = {
        item["source"]
        for item in json.loads((pareto.store.run_dir / "resolved/prompts/assets.json").read_text())["assets"]
    }
    assert {
        "plugins/meta_are/pareto/prompts/evolve.md",
        "methods/paretosaddler/methodology/system/optimizer-invariants.md",
        "methods/paretosaddler/methodology/skills/history-analysis/SKILL.md",
    } <= sources
    compositions = json.loads((pareto.store.run_dir / "resolved/prompts/compositions.json").read_text())
    assert "pareto.evolve.steering" in compositions["compositions"]


@pytest.mark.parametrize("method", ["autosaddler", "activesaddler"])
def test_meta_are_research_mutation_scope_is_for_paretosaddler_only(tmp_path: Path, method: str) -> None:
    """The ParetoSaddler research branch's mutation scope (every app under ``are/simulation/apps``) is rejected for
    the other methods, which keep the approved scope."""
    config_path = _write_integration_fixture(tmp_path)
    if method == "activesaddler":
        config_path = _activesaddler_config(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["scenario"]["settings"]["writable_paths"][3] = "are/simulation/apps"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: ScriptedMetaAREProvider()

    with pytest.raises(ValueError, match="runs only with method 'paretosaddler', not '" + method):
        build_runtime(config_path, run_id="research-scope", registry=registry)


def _single_retry_config(tmp_path: Path, *, infrastructure_retries: int) -> Path:
    """A ParetoSaddler run (single-key retries) that stops after the seed's development evaluation of three
    repetitions."""
    config_path = _paretosaddler_config(
        _write_integration_fixture(tmp_path, infrastructure_retries=infrastructure_retries, repetitions=3)
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["optimization"]["budget"]["max_rollouts"] = 1
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


def _attempt_keys(store) -> list[tuple[int, int]]:
    return [
        (event.payload["repetition"], event.payload["attempt_number"])
        for event in store.events_of_type("EvaluationAttemptStarted")
    ]


@pytest.mark.parametrize("boundary", ["ModelUsageObserved", "EvaluationAttemptCompleted"])
def test_meta_are_single_retry_resume_preserves_recovered_repetitions(tmp_path: Path, boundary: str) -> None:
    """A run stopped inside a single-key retry resumes it from its durable completion, without recounting the
    repetitions it already recorded (ported from the research branch)."""
    pytest.importorskip("numpy")
    config_path = _single_retry_config(tmp_path, infrastructure_retries=1)
    runner = ScriptedMetaARERunner(first_attempt_missing_keys=(("dev-a", 1), ("dev-a", 2)), cached_input_tokens=3)
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: ScriptedMetaAREProvider()
    interrupted = build_runtime(config_path, run_id="single-retry-resume", registry=registry)
    interrupted.scenario.evaluator.runner = runner

    def interrupt(event):
        if (
            event.event_type == boundary
            and event.payload.get("attempt_number") == 2
            and event.payload.get("repetition") == 1
        ):
            raise RuntimeError("interrupt during single retry")

    interrupted.store.transition_hook = interrupt
    with pytest.raises(RuntimeError, match="interrupt during single retry"):
        interrupted.orchestrator.run()
    assert runner.execution_settings == [(3, None), (1, 1)]

    resumed = build_runtime(config_path, run_id="single-retry-resume", registry=registry)
    resumed.scenario.evaluator.runner = runner
    assert resumed.orchestrator.run().iterations == 0
    # The interrupted retry's durable output is reused (no relaunch); the second missing key gets its own retry.
    assert runner.execution_settings == [(3, None), (1, 1), (1, 1)]
    assert _attempt_keys(resumed.store) == [(0, 1), (1, 1), (2, 1), (1, 2), (2, 2)]
    completed = resumed.store.events_of_type("EvaluationAttemptCompleted")
    assert [event.payload["observation"]["repetition"] for event in completed] == [0, 1, 2]
    assert len(resumed.store.events_of_type("ModelUsageObserved")) == 3


def test_meta_are_single_retry_resume_completes_the_pending_retry_of_an_invalid_key(tmp_path: Path) -> None:
    """A key whose first attempt was invalid is recorded; a run stopped after its single retry's durable completion
    completes that pending retry from the recorded output instead of retrying it again."""
    pytest.importorskip("numpy")
    config_path = _single_retry_config(tmp_path, infrastructure_retries=1)

    class BoundedRunner(ScriptedMetaARERunner):
        def __init__(self, **options) -> None:
            super().__init__(**options)
            self.launches: dict[Path, int] = {}

        def run(self, *, attempt_dir, **kwargs):
            self.launches[attempt_dir] = self.launches.get(attempt_dir, 0) + 1
            assert self.launches[attempt_dir] <= 2, f"attempt {attempt_dir} is launched again and again"
            return super().run(attempt_dir=attempt_dir, **kwargs)

    runner = BoundedRunner(invalid_attempts=1, cached_input_tokens=3)
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: ScriptedMetaAREProvider()
    interrupted = build_runtime(config_path, run_id="single-retry-pending", registry=registry)
    interrupted.scenario.evaluator.runner = runner

    def interrupt(event):
        if event.event_type == "ModelUsageObserved" and event.payload.get("attempt_number") == 2:
            raise RuntimeError("interrupt during single retry")

    interrupted.store.transition_hook = interrupt
    with pytest.raises(RuntimeError, match="interrupt during single retry"):
        interrupted.orchestrator.run()
    assert runner.execution_settings == [(3, None), (1, 1)]

    resumed = build_runtime(config_path, run_id="single-retry-pending", registry=registry)
    resumed.scenario.evaluator.runner = runner
    assert resumed.orchestrator.run().iterations == 0
    assert runner.execution_settings == [(3, None), (1, 1), (1, 1), (1, 1)]
    assert _attempt_keys(resumed.store) == [(0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2)]
    completed = [event.payload["observation"] for event in resumed.store.events_of_type("EvaluationAttemptCompleted")]
    assert [(item["repetition"], item["disposition"]) for item in completed] == [
        (0, "execution_error"),
        (1, "execution_error"),
        (2, "execution_error"),
        (0, "task_failure"),
        (1, "task_failure"),
        (2, "task_failure"),
    ]
    assert len(resumed.store.events_of_type("ModelUsageObserved")) == 6


@pytest.mark.parametrize("last_retry_fails", [False, True])
def test_meta_are_single_retries_preserve_success_across_retry_rounds(tmp_path: Path, last_retry_fails: bool) -> None:
    """Each invalid key is retried alone until it is valid or its own attempts are exhausted (ported from the
    research branch)."""
    pytest.importorskip("numpy")
    config_path = _single_retry_config(tmp_path, infrastructure_retries=2)

    class MixedRunner(ScriptedMetaARERunner):
        def run(self, **kwargs):
            result = super().run(**kwargs)
            if len(self.calls) == 3 or (last_retry_fails and len(self.calls) == 5):
                rows = [json.loads(line) for line in result.raw_results.read_text().splitlines()]
                for row in rows:
                    row["metadata"]["has_exception"] = True
                result.raw_results.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return result

    runner = MixedRunner(invalid_attempts=1, cached_input_tokens=3)
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: ScriptedMetaAREProvider()
    runtime = build_runtime(config_path, run_id="single-retry-rounds", registry=registry)
    runtime.scenario.evaluator.runner = runner
    if last_retry_fails:
        with pytest.raises(RuntimeError, match="retained invalid keys after bounded retries"):
            runtime.orchestrator.run()
    else:
        runtime.orchestrator.run()
    assert runner.execution_settings == [(3, None), (1, 1), (1, 1), (1, 1), (1, 1)]
    assert _attempt_keys(runtime.store) == [(0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2), (1, 3)]
    assert len(runtime.store.events_of_type("ModelUsageObserved")) == 7
    completed = runtime.store.events_of_type("EvaluationAttemptCompleted")
    for repetition in (0, 2):
        recovered = [event.payload["observation"] for event in completed if event.payload["repetition"] == repetition]
        assert len(recovered) == 2
        assert recovered[-1]["disposition"] == "task_failure"


def test_meta_are_single_retries_stop_when_a_key_has_no_attempts_left(tmp_path: Path) -> None:
    """Once one invalid key has used its attempts the evaluation fails, without paying for the other keys'
    retries."""
    pytest.importorskip("numpy")
    config_path = _single_retry_config(tmp_path, infrastructure_retries=1)

    class SecondRunInvalid(ScriptedMetaARERunner):
        def run(self, **kwargs):
            result = super().run(**kwargs)
            if len(self.calls) == 2:
                rows = [json.loads(line) for line in result.raw_results.read_text().splitlines()]
                for row in rows:
                    row["metadata"]["has_exception"] = True
                result.raw_results.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return result

    runner = SecondRunInvalid(invalid_attempts=1, cached_input_tokens=3)
    registry = default_registry()
    registry.providers["scripted_meta_are"] = lambda **_kwargs: ScriptedMetaAREProvider()
    runtime = build_runtime(config_path, run_id="single-retry-exhausted", registry=registry)
    runtime.scenario.evaluator.runner = runner
    with pytest.raises(RuntimeError, match="retained invalid keys after bounded retries"):
        runtime.orchestrator.run()
    # Repetition 0 failed its single retry, its last attempt; repetitions 1 and 2 are not retried.
    assert runner.execution_settings == [(3, None), (1, 1)]
    assert _attempt_keys(runtime.store) == [(0, 1), (1, 1), (2, 1), (0, 2)]


def _write_integration_fixture(
    tmp_path: Path,
    *,
    infrastructure_retries: int = 0,
    development_case_ids: tuple[str, ...] = ("dev-a",),
    repetitions: int = 1,
) -> Path:
    source = tmp_path / "meta-are"
    source.mkdir()
    (source / "pyproject.toml").write_text(
        "[project]\nname = 'meta-are-fixture'\nversion = '0.0.0'\n",
        encoding="utf-8",
    )
    (source / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (source / "hook.json").write_text('{"hooks":{"PreToolUse":[]}}\n', encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=source, check=True)
    subprocess.run(["git", "add", "."], cwd=source, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=source,
        check=True,
    )
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=source,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for case_id in ("train-a", *development_case_ids):
        (dataset / f"{case_id}.json").write_text(
            json.dumps({"id": case_id}) + "\n",
            encoding="utf-8",
        )
    train_manifest = tmp_path / "train.json"
    train_manifest.write_text('["train-a"]\n', encoding="utf-8")
    development_manifest = tmp_path / "development.json"
    development_manifest.write_text(
        json.dumps(list(development_case_ids)) + "\n",
        encoding="utf-8",
    )
    test_manifest = tmp_path / "test-universe-22.json"
    test_manifest.write_text('["test-a"]\n', encoding="utf-8")
    dataset_revision = "b" * 40
    dataset_descriptor = dataset / ".autosaddler-gaia2-source.json"
    dataset_descriptor.write_text(
        json.dumps(
            {
                "schema_version": "autosaddler-meta-are-scenarios/v1",
                "repo_id": "meta-agents-research-environments/gaia2",
                "source_revision": dataset_revision,
                "split": "validation",
                "manifests": [
                    {"path": str(path), "sha256": sha256_digest(path.read_bytes())}
                    for path in (train_manifest, development_manifest)
                ],
                "files": [
                    {
                        "scenario_id": case_id,
                        "path": f"{case_id}.json",
                        "bytes": len((dataset / f"{case_id}.json").read_bytes()),
                        "sha256": sha256_digest((dataset / f"{case_id}.json").read_bytes()),
                    }
                    for case_id in ("train-a", *development_case_ids)
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    demo = tmp_path / "demo-filesystem"
    demo.mkdir()
    (demo / "README.txt").write_text("fixture\n", encoding="utf-8")
    demo_revision = "a" * 40
    demo_descriptor = tmp_path / "demo-source.json"
    demo_descriptor.write_text(
        json.dumps({"source_revision": demo_revision}) + "\n",
        encoding="utf-8",
    )
    demo_manifest = tmp_path / "demo-manifest.json"
    demo_manifest.write_text(
        json.dumps({"files": ["README.txt"]}) + "\n",
        encoding="utf-8",
    )

    config = {
        "schema_version": "autosaddler/v3",
        "method": {"type": "autosaddler"},
        "scenario": {
            "type": "meta_are",
            "settings": {
                "source_repo": str(source),
                "base_revision": revision,
                "data_mode": "local_only",
                "dataset_root": str(dataset),
                "dataset_source_revision": dataset_revision,
                "dataset_source_descriptor": str(dataset_descriptor),
                "train_manifest": str(train_manifest),
                "development_manifest": str(development_manifest),
                "test_manifest": str(test_manifest),
                "writable_paths": [
                    "are/simulation/agents/default_agent",
                    "are/simulation/agents/are_simulation_agent_config.py",
                    "are/simulation/agents/agent_config_builder.py",
                    "are/simulation/apps/agent_user_interface.py",
                    "hook.json",
                ],
                "forbidden_paths": [
                    "are/simulation/validation",
                    "are/simulation/scenarios",
                    "are/simulation/benchmark",
                    "are/simulation/benchmark.py",
                    "are/simulation/tests",
                    "are/simulation/data",
                    "are/simulation/data_handler",
                    "are/simulation/checkpoint",
                    "are/simulation/tutorials",
                    "are/simulation/gui",
                ],
                "demo_filesystem_root": str(demo),
                "demo_filesystem_source_revision": demo_revision,
                "demo_filesystem_source_descriptor": str(demo_descriptor),
                "demo_filesystem_manifest": str(demo_manifest),
                "benchmark_config": "search",
                "benchmark_split": "validation",
                "agent": "default",
                "model": "task-model",
                "model_provider": "fixture",
                "model_wire_api": "chat_completions",
                "model_endpoint": None,
                "reasoning_effort": None,
                "judge_model": "judge-model",
                "judge_provider": "fixture",
                "judge_endpoint": None,
                "scenario_timeout_seconds": 30,
                "process_completion_grace_seconds": 60,
                "verification_timeout_seconds": 30,
                "repetitions": repetitions,
                "max_concurrent": 1,
                "infrastructure_retries": infrastructure_retries,
                "import_check": "import json",
                "capability_phase_iterations": 1,
            },
        },
        "optimization": {
            "task_selection": {"type": "epoch_shuffled", "batch_size": 1},
            "gate": {"type": "strict_improvement"},
            "development": {"type": "full_on_accept"},
            "final_selection": {"type": "best_on_development"},
            "budget": {"max_rollouts": 20, "max_iterations": 1},
            "diagnosis_patch_timeout_seconds": 30,
        },
        "provider": {
            "type": "scripted_meta_are",
            "capabilities": [
                "read_workspace",
                "edit_workspace",
                "run_commands",
                "load_skills",
            ],
            "settings": {},
        },
        "storage": {"type": "local", "run_root": str(tmp_path / "runs")},
    }
    config_path = tmp_path / "autosaddler.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path
