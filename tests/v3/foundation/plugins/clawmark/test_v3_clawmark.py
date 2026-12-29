"""The ClawMark plugin without Docker, models or OpenClaw: settings, runs, evaluation, evidence, verification, prompts."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path, PurePosixPath

import pytest

from autosaddler.v3.core.attempts import EventEvaluationAttemptSink
from autosaddler.v3.core.domain import ArtifactRef, Candidate, Case, sha256_digest
from autosaddler.v3.core.ports import EvaluationContext, MaterializedHarness
from autosaddler.v3.harness.git import GitVerificationContext
from autosaddler.v3.plugins.clawmark.build import OpenClawSourceBuilder, write_compose_with_mounts
from autosaddler.v3.plugins.clawmark.config import ClawMarkSettings, RoutingSettings, manifest_case_ids, task_path
from autosaddler.v3.plugins.clawmark.evaluator import ClawMarkEvaluator
from autosaddler.v3.plugins.clawmark.evidence import ClawMarkEvidenceBuilder
from autosaddler.v3.plugins.clawmark.prompt_pack import ClawMarkPromptPack, clawmark_prompt_composition_entity
from autosaddler.v3.plugins.clawmark.runner import (
    TaskRun,
    TaskRunRequest,
    detect_infrastructure_failure,
    trace_usage,
    write_timeout_failure_result,
)
from autosaddler.v3.plugins.clawmark.routing import supervised_command
from autosaddler.v3.plugins.clawmark.verification import ClawMarkVerifier
from autosaddler.v3.storage.local import LocalRunStore

TRAIN = ["hr_task1", "hr_task2", "eda_task1"]
DEV = ["pm_task1"]
TEST = ["legal_assistant_task1"]
BUILD = "mkdir -p dist && cp src/main.js dist/main.js"


# --- settings -----------------------------------------------------------------------------------------------------


def test_task_ids_map_to_clawmark_task_directories() -> None:
    assert task_path("ecommerce_task7") == "tasks/ecommerce/task7"
    assert task_path("clinical_assistant_task12") == "tasks/clinical_assistant/task12"
    with pytest.raises(ValueError, match="<domain>_task<N>"):
        task_path("tasks/ecommerce/task7")


def test_manifests_keep_order_and_reject_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "train.json"
    path.write_text(json.dumps({"train": ["hr_task2", "hr_task1"]}))
    assert manifest_case_ids(path) == ("hr_task2", "hr_task1")
    path.write_text(json.dumps(["hr_task1", "hr_task1"]))
    with pytest.raises(ValueError, match="duplicate"):
        manifest_case_ids(path)


def test_settings_resolve_cases_and_defaults(tmp_path: Path) -> None:
    settings = ClawMarkSettings.from_mapping(_settings(tmp_path), base_dir=tmp_path)
    train, development = settings.load_cases()
    assert [case.case_id for case in train] == TRAIN
    assert [case.case_id for case in development] == DEV
    assert train[0].payload["task_path"] == "tasks/hr/task1"
    assert settings.writable_paths == (PurePosixPath("."),)
    assert settings.forbidden_paths == tuple(PurePosixPath(path) for path in ("tasks", "node_modules", "dist"))
    assert settings.patch_phase_mode == "mixed"
    assert settings.routing is None
    assert settings.test_case_count == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"unknown": 1}, "unexpected=\\['unknown'\\]"),
        ({"patch_phase_mode": "iterations"}, "patch_phase_mode"),
        ({"development_manifest": "train.json"}, "disjoint"),
        ({"openclaw_config_path": "config/missing.yaml"}, "no OpenClaw config"),
    ],
)
def test_settings_reject_invalid_values(tmp_path: Path, change: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ClawMarkSettings.from_mapping({**_settings(tmp_path), **change}, base_dir=tmp_path)


def test_settings_require_every_task_definition(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    (tmp_path / "clawmark/tasks/eda/task1/task.py").unlink()
    with pytest.raises(ValueError, match="eda_task1"):
        ClawMarkSettings.from_mapping(settings, base_dir=tmp_path)


def test_routing_starts_a_sidecar_only_when_it_is_fully_configured(tmp_path: Path) -> None:
    base = _settings(tmp_path)
    (tmp_path / "clawopt/scripts").mkdir(parents=True)
    (tmp_path / "clawopt/scripts/sidecar.py").write_text("")
    (tmp_path / "proxy.yaml").write_text("{}")
    routing = {"clawopt_repo": "clawopt", "proxy_config": "proxy.yaml", "proxy_port": 9000, "served_model_id": "m"}

    def load(**change: object) -> RoutingSettings | None:
        return ClawMarkSettings.from_mapping({**base, "routing": {**routing, **change}}, base_dir=tmp_path).routing

    default = load()
    assert default is not None and not default.start_sidecar and default.sidecar_script is None
    with pytest.raises(ValueError, match="sidecar_script and routing.sidecar_port_variable"):
        load(start_sidecar=True, sidecar_script="scripts/sidecar.py")
    sidecar = load(start_sidecar=True, sidecar_script="scripts/sidecar.py", sidecar_port_variable="SIDECAR_PORT")
    assert sidecar is not None
    assert sidecar.sidecar_script == tmp_path / "clawopt/scripts/sidecar.py"
    assert sidecar.sidecar_port_variable == "SIDECAR_PORT"


# --- runs and infrastructure failures ------------------------------------------------------------------------------


def test_scored_runs_are_not_infrastructure_failures(tmp_path: Path) -> None:
    run = _task_run(tmp_path, {"score": 0.5})
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps({"status": 200, "prompt_tokens": 10, "completion_tokens": 2}) + "\n")
    assert detect_infrastructure_failure(run, trace) is None
    assert trace_usage(trace) == [{"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 2}]


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        ({"status": 429, "error": "Too Many Requests"}, "provider_rate_limit"),
        ({"status": 503, "error": "upstream"}, "provider_transport_failure"),
        ({"status": 200, "error": "ECONNREFUSED 127.0.0.1:9040"}, "provider_transport_failure"),
    ],
)
def test_provider_failures_in_the_proxy_trace_are_infrastructure(tmp_path: Path, row: dict, reason: str) -> None:
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps(row) + "\n")
    failure = detect_infrastructure_failure(_task_run(tmp_path, {"score": 0.0}), trace)
    assert failure is not None and failure["reason"] == reason


def test_notion_conflicts_are_infrastructure(tmp_path: Path) -> None:
    run = _task_run(tmp_path, None)
    run.log_path.write_text(
        'ERROR clawmark.main: Task hr_task1 failed: Notion API error 409 {"code":"conflict_error"}\n'
    )
    failure = detect_infrastructure_failure(run, None)
    assert failure is not None and failure["reason"] == "benchmark_state_conflict"


def test_a_timeout_is_scored_as_task_failure(tmp_path: Path) -> None:
    result_dir = write_timeout_failure_result(tmp_path / "run", "hr_task1", timeout_seconds=1800, result_dir=None)
    value = json.loads((result_dir / "result.json").read_text())
    assert value["score"] == 0.0 and value["timeout"]["scored_as"] == "task_failure"


# --- evaluation ----------------------------------------------------------------------------------------------------


def test_evaluation_scores_runs_and_passes_only_full_scores(tmp_path: Path) -> None:
    runner = _FakeRunner({"hr_task1": [1.0], "hr_task2": [0.25]})
    evaluation, store = _evaluate(tmp_path, runner, ["hr_task1", "hr_task2"])
    by_case = {item.case_id: item for item in evaluation.observations}
    assert (by_case["hr_task1"].disposition, by_case["hr_task1"].score) == ("success", 1.0)
    assert (by_case["hr_task2"].disposition, by_case["hr_task2"].score) == ("task_failure", 0.25)
    assert evaluation.attempted_rollouts == 2
    trace = store.read_json(by_case["hr_task2"].trace.uri)
    assert trace["status"] == "failed"
    assert trace["files"]["result"].endswith("hr_task2/result.json")


def test_infrastructure_failures_are_retried_then_recorded_as_execution_errors(tmp_path: Path) -> None:
    runner = _FakeRunner({"hr_task1": ["infra", 0.5], "hr_task2": ["infra", "infra", "infra"]})
    evaluation, store = _evaluate(tmp_path, runner, ["hr_task1", "hr_task2"], retries=2)
    by_case = {item.case_id: item for item in evaluation.observations}
    assert (by_case["hr_task1"].disposition, by_case["hr_task1"].score, by_case["hr_task1"].attempts) == (
        "task_failure",
        0.5,
        2,
    )
    assert (by_case["hr_task2"].disposition, by_case["hr_task2"].score, by_case["hr_task2"].attempts) == (
        "execution_error",
        None,
        3,
    )
    failed = store.events_of_type("EvaluationAttemptFailed")
    assert [event.payload["error_kind"] for event in failed] == ["provider_rate_limit"] * 3


def test_a_run_without_a_result_or_infrastructure_marker_scores_zero(tmp_path: Path) -> None:
    # As in the pre-V2 adapter: ClawMark died before grading, for no recognised infrastructure reason.
    evaluation, store = _evaluate(tmp_path, _FakeRunner({"hr_task1": ["missing"]}), ["hr_task1"], retries=2)
    observation = evaluation.observations[0]
    assert (observation.disposition, observation.score, observation.attempts) == ("task_failure", 0.0, 1)
    assert store.read_json(observation.trace.uri)["status"] == "missing"


def test_host_failures_stop_the_run_after_their_retries(tmp_path: Path) -> None:
    runner = _FakeRunner({"hr_task1": ["docker", "docker"]})
    with pytest.raises(RuntimeError, match="benchmark environment failed for hr_task1 after 2 attempts"):
        _evaluate(tmp_path, runner, ["hr_task1"], retries=1)
    failed = [event.payload["error_kind"] for event in _store_at(tmp_path).events_of_type("EvaluationAttemptFailed")]
    assert failed == ["host_environment_failure"] * 2


def test_a_fatal_failure_waits_for_running_attempts_before_releasing_the_worktree(tmp_path: Path) -> None:
    import threading
    import time

    events: list[str] = []
    lock = threading.Lock()

    class SlowRunner(_FakeRunner):
        def run(self, request: TaskRunRequest) -> TaskRun:
            if request.task_id == "hr_task2":
                time.sleep(0.5)
            result = super().run(request)
            with lock:
                events.append(f"finished:{request.task_id}")
            return result

    class ReleaseRecordingHarness(_FakeHarness):
        def materialize(self, candidate: Candidate, purpose: str) -> MaterializedHarness:
            materialized = super().materialize(candidate, purpose)
            return MaterializedHarness(
                root=materialized.root,
                candidate_id=materialized.candidate_id,
                release=lambda: events.append("released"),
            )

    runner = SlowRunner({"hr_task1": ["docker"], "hr_task2": [1.0], "eda_task1": [1.0]})
    with pytest.raises(RuntimeError, match="benchmark environment failed for hr_task1"):
        _evaluate(tmp_path, runner, ["hr_task1", "hr_task2", "eda_task1"], harness=ReleaseRecordingHarness)

    # The running key finished and was recorded before release; the queued key never started.
    assert events == ["finished:hr_task1", "finished:hr_task2", "released"]
    assert sorted(runner.calls) == ["hr_task1", "hr_task2"]
    store = _store_at(tmp_path)
    assert [event.payload["case_id"] for event in store.events_of_type("EvaluationAttemptCompleted")] == ["hr_task2"]
    assert [event.payload["case_id"] for event in store.events_of_type("EvaluationAttemptFailed")] == ["hr_task1"]


def test_a_fatal_failure_stops_other_keys_retrying(tmp_path: Path) -> None:
    import time

    class SlowRunner(_FakeRunner):
        def run(self, request: TaskRunRequest) -> TaskRun:
            if request.task_id == "hr_task2":
                # Still running when hr_task1 fails for the second time, after its one-second backoff.
                time.sleep(1.5)
            return super().run(request)

    runner = SlowRunner({"hr_task1": ["docker", "docker"], "hr_task2": ["infra", 1.0]})
    with pytest.raises(RuntimeError, match="benchmark environment failed for hr_task1 after 2 attempts"):
        _evaluate(tmp_path, runner, ["hr_task1", "hr_task2"], retries=1)
    assert sorted(runner.calls) == ["hr_task1", "hr_task1", "hr_task2"]
    failed = [event.payload["case_id"] for event in _store_at(tmp_path).events_of_type("EvaluationAttemptFailed")]
    assert sorted(failed) == ["hr_task1", "hr_task1", "hr_task2"]


def test_the_retry_budget_survives_a_resume(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        _evaluate(tmp_path, _FakeRunner({"hr_task1": ["docker", "docker"]}), ["hr_task1"], retries=1)
    # The failures before the resume used the whole budget: one more failure is final.
    again = _FakeRunner({"hr_task1": ["infra", 1.0]})
    evaluation, _ = _evaluate(tmp_path, again, ["hr_task1"], retries=1, fresh=False)
    assert again.calls == ["hr_task1"]
    assert (evaluation.observations[0].disposition, evaluation.observations[0].attempts) == ("execution_error", 3)


def test_completed_attempts_are_reused_on_resume(tmp_path: Path) -> None:
    runner = _FakeRunner({"hr_task1": [1.0]})
    _evaluate(tmp_path, runner, ["hr_task1"])
    again = _FakeRunner({})
    evaluation, _ = _evaluate(tmp_path, again, ["hr_task1"], fresh=False)
    assert again.calls == [] and evaluation.observations[0].score == 1.0


def test_evidence_exposes_rubric_and_absolute_trace_paths(tmp_path: Path) -> None:
    evaluation, store = _evaluate(tmp_path, _FakeRunner({"hr_task1": [0.5]}), ["hr_task1"])
    evidence = store.read_json(ClawMarkEvidenceBuilder(store=store).build(evaluation).uri)
    record = evidence["case_records"][0]
    assert record["status"] == "failed"
    run = record["runs"][0]
    assert run["rubric"] == [{"id": "check", "passed": False, "weight": 1.0}]
    assert Path(run["files"]["result"]).is_absolute() and Path(run["files"]["result"]).is_file()


# --- verification and builds ---------------------------------------------------------------------------------------


def test_builds_are_cached_by_source_and_mounted_read_only(tmp_path: Path) -> None:
    worktree = tmp_path / "worktree"
    (worktree / "src").mkdir(parents=True)
    (worktree / "src/main.js").write_text("1")
    builder = _builder(tmp_path)
    built = builder.ensure_built(worktree)
    assert (built / "main.js").read_text() == "1" and not (worktree / "dist").exists()
    assert builder.cached(worktree) == built
    compose = tmp_path / "base.yaml"
    compose.write_text("services:\n  main:\n    image: clawmark-main:latest\n")
    merged = write_compose_with_mounts(compose, builder.compose_mounts(built, worktree), tmp_path / "compose.yaml")
    assert f"{built.resolve()}:/usr/lib/node_modules/openclaw/dist:ro" in merged.read_text()


def test_verifier_builds_the_committed_content_and_rejects_broken_builds(tmp_path: Path) -> None:
    repo = _git_repo(tmp_path / "repo", {"src/main.js": "1", "config/clawopt-harness.yaml": "gateway: {}\n"})
    workspace = tmp_path / "workspace"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(workspace), "HEAD"], cwd=repo, check=True, capture_output=True
    )
    (workspace / "src/main.js").write_text("2")
    builder = _builder(tmp_path)
    verifier = ClawMarkVerifier(
        builder=builder,
        openclaw_config_path=PurePosixPath("config/clawopt-harness.yaml"),
        config_validation_image=None,
        scratch_root=tmp_path / "scratch",
    )
    verdict = verifier(_verification(workspace, ["src/main.js"]))
    assert verdict.accepted
    assert (builder.cached(workspace) / "main.js").read_text() == "2"

    (workspace / "src/main.js").unlink()
    verdict = verifier(_verification(workspace, ["src/main.js"]))
    assert not verdict.accepted and verdict.check == "openclaw_build"

    (workspace / "src/main.js").write_text("3")
    (workspace / "config/clawopt-harness.yaml").write_text("gateway: [unclosed\n")
    verdict = verifier(_verification(workspace, ["config/clawopt-harness.yaml", "src/main.js"]))
    assert not verdict.accepted and verdict.check == "openclaw_config"



def _verifier_workspace(tmp_path: Path, files: dict[str, str]) -> tuple[Path, ClawMarkVerifier]:
    repo = _git_repo(tmp_path / "repo", files)
    workspace = tmp_path / "workspace"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(workspace), "HEAD"], cwd=repo, check=True, capture_output=True
    )
    verifier = ClawMarkVerifier(
        builder=_builder(tmp_path),
        openclaw_config_path=PurePosixPath("config/clawopt-harness.yaml"),
        config_validation_image=None,
        scratch_root=tmp_path / "scratch",
    )
    return workspace, verifier


def test_verifier_rejects_a_changed_path_that_is_a_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside.js"
    outside.write_text("outside")
    workspace, verifier = _verifier_workspace(tmp_path, {"src/main.js": "1"})
    (workspace / "src/main.js").unlink()
    (workspace / "src/main.js").symlink_to(outside)

    verdict = verifier(_verification(workspace, ["src/main.js"]))

    assert not verdict.accepted and verdict.check == "symlink"
    assert verifier.builder.cached(workspace) is None


def test_verifier_does_not_write_through_a_symlink_in_the_parent_candidate(tmp_path: Path) -> None:
    outside = tmp_path / "outside.js"
    outside.write_text("outside")
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src/link.js").symlink_to(outside)
    workspace, verifier = _verifier_workspace(tmp_path, {"src/main.js": "1"})
    (workspace / "src/link.js").unlink()
    (workspace / "src/link.js").write_text("replaced")
    (workspace / "src/main.js").write_text("2")

    verdict = verifier(_verification(workspace, ["src/link.js", "src/main.js"]))

    assert verdict.accepted
    assert outside.read_text() == "outside"
    assert (verifier.builder.cached(workspace) / "main.js").read_text() == "2"


def test_config_validation_sends_the_config_on_stdin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], dict]] = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")

    monkeypatch.setattr("autosaddler.v3.plugins.clawmark.verification.subprocess.run", fake_run)
    verifier = ClawMarkVerifier(
        builder=_builder(tmp_path),
        openclaw_config_path=PurePosixPath("config/clawopt-harness.yaml"),
        config_validation_image="clawmark-main:latest",
        scratch_root=tmp_path / "scratch",
    )

    assert verifier.validate_config("gateway:\n  marker: config-marker-value\n") == (True, "{}")

    [(command, kwargs)] = calls
    assert "config-marker-value" not in " ".join(command)
    assert command[:4] == ["docker", "run", "--rm", "-i"]
    data = json.loads(kwargs["input"])
    assert data["gateway"] == {"marker": "config-marker-value"}
    assert data["models"]["providers"]["bench"]["baseUrl"] == "http://localhost/v1"


def test_config_validation_fails_open_when_docker_cannot_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_run(command, **kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr("autosaddler.v3.plugins.clawmark.verification.subprocess.run", broken_run)
    verifier = ClawMarkVerifier(
        builder=_builder(tmp_path),
        openclaw_config_path=PurePosixPath("config/clawopt-harness.yaml"),
        config_validation_image="clawmark-main:latest",
        scratch_root=tmp_path / "scratch",
    )
    valid, detail = verifier.validate_config("gateway: {}\n")
    assert valid and detail.startswith("validation skipped")


# --- prompts -------------------------------------------------------------------------------------------------------


def test_mixed_phase_offers_both_patch_skills(tmp_path: Path) -> None:
    store = _store(tmp_path)
    spec = _pack(store, "mixed").session("diagnose_patch", _diagnosis_context(store))
    assert {"capability-patch", "steering-patch", "patch-verification"} <= set(spec.skills)
    assert spec.mutation_label == "mixed"
    context = json.loads(spec.workspace_files[".autosaddler/session_context.json"])
    assert context["patch_phase"] == "mixed"
    assert context["mutation_scope"]["forbidden_paths"] == ["tasks", "node_modules", "dist"]
    assert "train_case_ids" in context


def test_full_coverage_switches_to_steering_after_the_batch_that_covers_training(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pack = _pack(store, "full_coverage")
    for number, batch in enumerate([["hr_task1", "hr_task2"], ["eda_task1", "hr_task1"], ["hr_task2", "eda_task1"]]):
        store.append("BatchSampled", f"batch-{number}", {"iteration": number, "case_ids": batch})
    assert [pack.patch_phase(number) for number in range(3)] == ["capability", "capability", "steering"]
    spec = pack.session("diagnose_patch", {**_diagnosis_context(store), "iteration": 2})
    assert "steering-patch" in spec.skills and "capability-patch" not in spec.skills


def test_full_coverage_can_force_the_transition(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pack = _pack(store, "full_coverage", capability_phase_max_iterations=1)
    store.append("BatchSampled", "batch-0", {"iteration": 0, "case_ids": ["hr_task1"]})
    store.append("BatchSampled", "batch-1", {"iteration": 1, "case_ids": ["hr_task2"]})
    assert [pack.patch_phase(number) for number in range(3)] == ["capability", "capability", "steering"]


def test_selection_does_not_see_the_batch_and_compositions_are_recorded(tmp_path: Path) -> None:
    store = _store(tmp_path)
    candidate = sha256_digest("seed")
    spec = _pack(store, "mixed").session(
        "evolve", {"iteration": 0, "candidate_ids": [candidate], "component_source_options": {}}
    )
    assert "train_case_ids" not in json.loads(spec.workspace_files[".autosaddler/session_context.json"])
    assert spec.output_schema["properties"]["parent_ids"]["items"]["enum"] == [candidate]
    record = clawmark_prompt_composition_entity()
    assert set(record["compositions"]) >= {"diagnose_patch.mixed", "diagnose_patch.capability", "evolve"}


# --- helpers -------------------------------------------------------------------------------------------------------


class _FakeRunner:
    """Writes a ClawMark-shaped result for each scripted outcome.

    ``"infra"`` simulates a provider rate limit, ``"docker"`` an unreachable Docker daemon and ``"missing"`` a ClawMark
    crash that left no result.
    """

    def __init__(self, outcomes: dict[str, list]) -> None:
        self.outcomes = {key: list(value) for key, value in outcomes.items()}
        self.calls: list[str] = []

    def run(self, request: TaskRunRequest) -> TaskRun:
        self.calls.append(request.task_id)
        outcome = self.outcomes[request.task_id].pop(0)
        result_dir = request.results_dir / "gpt" / request.task_id
        result_dir.mkdir(parents=True)
        log = request.results_dir.parent / f"clawmark_{request.task_id}.log"
        if outcome == "missing":
            log.write_text("Traceback (most recent call last):\n")
            return TaskRun(request.task_id, request.results_dir, None, log, False, 1)
        if outcome == "docker":
            # ClawMark could not start its containers, so it never wrote a result.
            log.write_text("ERROR Cannot connect to the Docker daemon at unix:///var/run/docker.sock\n")
            return TaskRun(request.task_id, request.results_dir, None, log, False, 1)
        if outcome == "infra":
            log.write_text("ok\n")
            (result_dir / "result.json").write_text(json.dumps({"score": 0.0, "stages": [], "rubric": []}))
            (result_dir / "messages.jsonl").write_text(
                json.dumps({"message": {"errorMessage": "openai provider error 429 Too Many Requests"}}) + "\n"
            )
        else:
            log.write_text("ok\n")
            (result_dir / "result.json").write_text(
                json.dumps(
                    {
                        "score": outcome,
                        "rubric": [{"id": "check", "passed": outcome >= 1.0, "weight": 1.0}],
                        "stages": [{"stage": "stage0", "success": True, "verification": {"check": outcome >= 1.0}}],
                    }
                )
            )
            (result_dir / "messages.jsonl").write_text('{"role": "assistant"}\n')
        return TaskRun(
            task_id=request.task_id,
            results_dir=request.results_dir,
            result_dir=result_dir,
            log_path=log,
            timed_out=False,
            return_code=0,
        )


class _FakeHarness:
    def __init__(self, root: Path) -> None:
        self.root = root

    def materialize(self, candidate: Candidate, purpose: str) -> MaterializedHarness:
        worktree = self.root / f"{purpose}-{candidate.candidate_id.removeprefix('sha256:')[:8]}"
        (worktree / "src").mkdir(parents=True, exist_ok=True)
        (worktree / "src/main.js").write_text("seed")
        return MaterializedHarness(root=worktree, candidate_id=candidate.candidate_id, release=lambda: None)


def _evaluate(tmp_path: Path, runner, case_ids, *, retries: int = 0, fresh: bool = True, harness=None):
    store = _store(tmp_path) if fresh else LocalRunStore(run_dir=tmp_path / "run", run_id="run")
    compose = tmp_path / "compose.yaml"
    compose.write_text("services:\n  main:\n    image: clawmark-main:latest\n")
    evaluator = ClawMarkEvaluator(
        harness_space=(harness or _FakeHarness)(tmp_path / "worktrees"),
        runner=runner,
        builder=_builder(tmp_path),
        base_compose=compose,
        clawmark_repo=tmp_path / "clawmark",
        openclaw_config_path=PurePosixPath("config/clawopt-harness.yaml"),
        model="gpt",
        api_format="openai-responses",
        router=None,
        train_max_concurrent=2,
        development_max_concurrent=2,
        infrastructure_retries=retries,
        rate_limit_backoff_seconds=0.0,
        rate_limit_backoff_jitter_seconds=0.0,
        evaluator_fingerprint="clawmark/test",
        artifact_root=store.run_dir,
    )
    candidate = Candidate(
        candidate_id=sha256_digest("seed"), parent_ids=(), space="git", artifact=ArtifactRef(uri="c", kind="git-tree")
    )
    cases = [Case(case_id=case_id, split="train", payload={"task_path": task_path(case_id)}) for case_id in case_ids]
    context = EvaluationContext(
        run_id="run",
        operation_id="evaluation",
        iteration=0,
        purpose="train_before",
        split="train",
        repetitions=1,
        capture_traces=True,
        artifact_dir=store.run_dir / "evaluations/one",
        attempt_sink=EventEvaluationAttemptSink(store=store, evaluation_operation_id="evaluation"),
    )
    return asyncio.run(evaluator.evaluate(candidate, cases, context)), store


def _store_at(tmp_path: Path) -> LocalRunStore:
    return LocalRunStore(run_dir=tmp_path / "run", run_id="run")


def _builder(tmp_path: Path) -> OpenClawSourceBuilder:
    return OpenClawSourceBuilder(
        cache_dir=tmp_path / "build_cache",
        build_command=BUILD,
        source_paths=("src",),
        install_path="/usr/lib/node_modules/openclaw",
        build_timeout_seconds=60,
    )


def _task_run(tmp_path: Path, result: dict | None) -> TaskRun:
    results_dir = tmp_path / "attempt/run"
    result_dir = None
    if result is not None:
        result_dir = results_dir / "gpt/hr_task1"
        result_dir.mkdir(parents=True)
        (result_dir / "result.json").write_text(json.dumps(result))
    log = tmp_path / "attempt/clawmark_hr_task1.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("")
    return TaskRun("hr_task1", results_dir, result_dir, log, False, 0)


def _settings(tmp_path: Path) -> dict:
    repo = _git_repo(tmp_path / "openclaw", {"src/main.js": "1", "config/clawopt-harness.yaml": "gateway: {}\n"})
    for case_id in TRAIN + DEV + TEST:
        task = tmp_path / "clawmark" / task_path(case_id) / "task.py"
        task.parent.mkdir(parents=True, exist_ok=True)
        task.write_text("RUBRIC = {}\n")
    (tmp_path / "compose.yaml").write_text("services:\n  main:\n    image: clawmark-main:latest\n")
    for name, ids in (("train", TRAIN), ("dev", DEV), ("test", TEST)):
        (tmp_path / f"{name}.json").write_text(json.dumps({name: ids}))
    return {
        "source_repo": str(repo),
        "base_revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip(),
        "clawmark_repo": "clawmark",
        "compose_file": "compose.yaml",
        "train_manifest": "train.json",
        "development_manifest": "dev.json",
        "test_manifest": "test.json",
        "build_command": BUILD,
        "model": "gpt-5.5-20260424",
        "api_format": "openai-responses",
    }


def _git_repo(path: Path, files: dict[str, str]) -> Path:
    for relative, text in files.items():
        (path / relative).parent.mkdir(parents=True, exist_ok=True)
        (path / relative).write_text(text)
    (path / ".gitignore").write_text("dist\nnode_modules\n")
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "seed"], cwd=path, check=True
    )
    return path


def _verification(workspace: Path, changed: list[str]) -> GitVerificationContext:
    parent = Candidate(
        candidate_id=sha256_digest("seed"), parent_ids=(), space="git", artifact=ArtifactRef(uri="c", kind="git-tree")
    )
    return GitVerificationContext(
        parent=parent,
        workspace=workspace,
        changed_paths=tuple(PurePosixPath(path) for path in changed),
        patch_label="mixed",
    )


def _store(tmp_path: Path) -> LocalRunStore:
    store = LocalRunStore(run_dir=tmp_path / "run", run_id="run")
    store.initialize(
        resolved_config={"schema_version": "autosaddler/v3"},
        resolved_entities={"resolved/component_graph.json": {"scenario": "clawmark"}},
    )
    return store


def _pack(store: LocalRunStore, mode: str, *, capability_phase_max_iterations: int = 0) -> ClawMarkPromptPack:
    return ClawMarkPromptPack(
        store=store,
        writable_paths=(PurePosixPath("."),),
        forbidden_paths=(PurePosixPath("tasks"), PurePosixPath("node_modules"), PurePosixPath("dist")),
        openclaw_config_path=PurePosixPath("config/clawopt-harness.yaml"),
        build_command=BUILD,
        train_case_ids=TRAIN,
        patch_phase_mode=mode,
        capability_phase_max_iterations=capability_phase_max_iterations,
    )


def _diagnosis_context(store: LocalRunStore) -> dict:
    evidence = store.write_json(
        "evidence/one/evidence.json",
        {"schema_version": "autosaddler-clawmark-evidence/v1", "case_records": []},
        kind="clawmark-training-evidence",
    )
    return {
        "iteration": 0,
        "candidate_ids": [sha256_digest("seed")],
        "train_case_ids": ["hr_task1"],
        "evidence": {"uri": evidence.uri, "kind": evidence.kind, "sha256": evidence.sha256, "bytes": evidence.bytes},
    }


def test_a_setup_failure_before_any_model_call_is_infrastructure(tmp_path: Path) -> None:
    run = _task_run(tmp_path, {"score": 0.0, "stages": [{"success": False, "error": "invalid_grant: Bad Request"}]})
    failure = detect_infrastructure_failure(run, None, model_calls=0)
    assert failure is not None and failure["reason"] == "benchmark_setup_failure"
    assert detect_infrastructure_failure(run, None, model_calls=3) is None
    assert detect_infrastructure_failure(run, None) is None


def _run_supervised(command: str, parent_pid: int) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        supervised_command(command, parent_pid=parent_pid, poll_seconds=0.1),
        shell=True,
        executable="/bin/bash",
        start_new_session=True,
    )


def test_router_process_stops_when_the_run_is_gone(tmp_path: Path) -> None:
    marker = tmp_path / "child.pid"
    run = subprocess.Popen(["sleep", "60"])
    supervised = _run_supervised(f"sleep 300 & echo $! > {marker}; wait", parent_pid=run.pid)
    try:
        for _ in range(50):
            if marker.exists() and marker.read_text().strip():
                break
            subprocess.run(["sleep", "0.1"], check=True)
        child = int(marker.read_text())
        run.kill()
        run.wait()
        assert supervised.wait(timeout=10) != 0
        with pytest.raises(ProcessLookupError):
            for _ in range(50):
                os.kill(child, 0)
                subprocess.run(["sleep", "0.1"], check=True)
    finally:
        run.kill()
        if supervised.poll() is None:
            os.killpg(supervised.pid, 9)


def test_router_process_exit_is_visible_while_the_run_lives() -> None:
    run = subprocess.Popen(["sleep", "60"])
    try:
        supervised = _run_supervised("exit 3", parent_pid=run.pid)
        assert supervised.wait(timeout=10) == 3
    finally:
        run.kill()


def _router(tmp_path: Path, *, workers: int = 1, start_sidecar: bool = False):
    from autosaddler.v3.plugins.clawmark.routing import ClawOptRouter

    (tmp_path / "clawopt/scripts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "clawopt/scripts/sidecar.py").write_text("")
    (tmp_path / "proxy.yaml").write_text("trace_dir: traces\n")
    routing = {"clawopt_repo": "clawopt", "proxy_config": "proxy.yaml", "proxy_port": 9000, "served_model_id": "m"}
    if start_sidecar:
        routing.update(start_sidecar=True, sidecar_script="scripts/sidecar.py", sidecar_port_variable="SIDECAR_PORT")
    settings = ClawMarkSettings.from_mapping({**_settings(tmp_path), "routing": routing}, base_dir=tmp_path).routing
    assert settings is not None
    return ClawOptRouter(settings, workers=workers, root=tmp_path / "router")


class _ExitedProcess:
    """Stands in for a router process; ``poll`` reports it exited, so ``_terminate`` never signals anything."""

    pid = -1
    returncode = 0

    def poll(self) -> int:
        return 0


def _in_thread(function) -> bool:
    """Run ``function`` in a daemon thread; return whether it finished within two seconds."""
    import threading

    thread = threading.Thread(target=function, daemon=True)
    thread.start()
    thread.join(timeout=2)
    return not thread.is_alive()


def test_router_stop_can_run_while_the_same_thread_holds_the_lock(tmp_path: Path) -> None:
    # A SIGTERM handler calls stop() on the main thread, possibly while that thread is inside the router.
    router = _router(tmp_path)

    def stop_inside_lock() -> None:
        with router._lock:
            router.stop()

    assert _in_thread(stop_inside_lock)


def test_router_waits_for_a_restarted_process_outside_the_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    router = _router(tmp_path, workers=2, start_sidecar=True)
    starts: list[str] = []
    waiting = threading.Semaphore(0)
    ready = threading.Event()

    def start_sidecar() -> None:
        starts.append("sidecar")
        router._sidecar = _ExitedProcess()

    def start_proxy(worker: int) -> None:
        starts.append(f"proxy_w{worker}")
        router._proxies[worker] = _ExitedProcess()

    def wait_ready(port, process, name) -> None:
        waiting.release()
        assert ready.wait(timeout=10)

    monkeypatch.setattr(router, "_start_sidecar", start_sidecar)
    monkeypatch.setattr(router, "_start_proxy", start_proxy)
    monkeypatch.setattr(router, "_wait_ready", wait_ready)
    monkeypatch.setattr(router, "_is_ready", lambda port, process: False)

    first = threading.Thread(target=router.ensure_worker_ready, args=(0,), daemon=True)
    second = threading.Thread(target=router.ensure_worker_ready, args=(1,), daemon=True)
    first.start()
    assert waiting.acquire(timeout=5)
    second.start()
    # The second worker joins the wait for the sidecar the first one restarted instead of restarting it again.
    assert waiting.acquire(timeout=5)
    assert starts == ["sidecar"]
    # stop() is not blocked behind the startup wait.
    assert _in_thread(router.stop)
    ready.set()
    first.join(timeout=5)
    second.join(timeout=5)
    assert sorted(starts) == ["proxy_w0", "proxy_w1", "sidecar"]


def test_router_closes_its_copy_of_the_process_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    router = _router(tmp_path, start_sidecar=True)
    logs: list = []

    def fake_popen(command, **kwargs):
        logs.append(kwargs["stdout"])
        assert not kwargs["stdout"].closed
        return _ExitedProcess()

    monkeypatch.setattr("autosaddler.v3.plugins.clawmark.routing.subprocess.Popen", fake_popen)
    router._start_sidecar()
    router._start_proxy(0)

    assert len(logs) == 2 and all(log.closed for log in logs)


def test_components_record_task_agent_usage_only_with_routing(tmp_path: Path, monkeypatch) -> None:
    """Per-task model usage comes from the routing proxies' traces; without routing there is none."""
    from autosaddler.v3.plugins.clawmark import plugin
    from autosaddler.v3.storage.local import LocalRunStore

    started: list[object] = []
    monkeypatch.setattr(plugin.ClawOptRouter, "start", lambda router: started.append(router))
    monkeypatch.setattr(plugin.atexit, "register", lambda function: None)
    monkeypatch.setattr(plugin, "_stop_on_termination", lambda router: None)
    settings = _settings(tmp_path)
    (tmp_path / "clawopt").mkdir()
    (tmp_path / "proxy.yaml").write_text("{}")
    routing = {"clawopt_repo": "clawopt", "proxy_config": "proxy.yaml", "proxy_port": 9000, "served_model_id": "m"}

    def build(name: str, value: dict):
        store = LocalRunStore(run_dir=tmp_path / name, run_id=name)
        return plugin.build_clawmark_components(
            settings=value, base_dir=tmp_path, run_dir=store.run_dir, store=store, ledger=None
        )

    assert not build("direct", settings).task_agent_usage
    assert not started
    assert build("routed", {**settings, "routing": routing}).task_agent_usage
    assert len(started) == 1
