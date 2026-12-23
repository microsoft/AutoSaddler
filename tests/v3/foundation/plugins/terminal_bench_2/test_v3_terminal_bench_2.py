"""The Terminal-Bench 2 plugin without Docker, models or Harbor: settings, Harbor runs, evaluation, evidence,
verification, prompts and wiring."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

from autosaddler.v3.core.attempts import EventEvaluationAttemptSink
from autosaddler.v3.core.domain import ArtifactRef, Candidate, Case, sha256_digest
from autosaddler.v3.core.ports import EvaluationContext, MaterializedHarness
from autosaddler.v3.harness.git import GitVerificationContext
from autosaddler.v3.plugins.terminal_bench_2.agent_wrapper.cancellation import run_cancellable
from autosaddler.v3.plugins.terminal_bench_2.config import (
    TerminalBench2Settings,
    agent_module_path,
    manifest_categories,
)
from autosaddler.v3.plugins.terminal_bench_2.evaluator import TerminalBench2Evaluator, resolve_agent_import_path
from autosaddler.v3.plugins.terminal_bench_2.evidence import TerminalBench2EvidenceBuilder
from autosaddler.v3.plugins.terminal_bench_2.harbor import (
    HarborRun,
    HarborRunner,
    HarborRunRequest,
    detect_infrastructure_failure,
    find_trial_dir,
    is_secret_kwarg,
    redact_agent_kwargs,
    trial_outcome,
)
from autosaddler.v3.plugins.terminal_bench_2.plugin import build_terminal_bench_2_components
from autosaddler.v3.plugins.terminal_bench_2.prompt_pack import (
    TerminalBench2PromptPack,
    terminal_bench_2_prompt_composition_entity,
)
from autosaddler.v3.plugins.terminal_bench_2.verification import TerminalBench2Verifier
from autosaddler.v3.storage.local import LocalRunStore

TRAIN = {"software-engineering": ["git-multibranch", "fix-git"], "security": ["crack-7z-hash"]}
DEV = {"data-science": ["mteb-retrieve"]}
TEST = {"games": ["chess-best-move"]}
PROJECT = PurePosixPath("reference_examples/terminal_bench_2")
BASELINE = '"""Vanilla baseline."""\n\nfrom harbor.agents.terminus_2 import Terminus2\n\nAgentHarness = Terminus2\n'
IMPORT_PATHS = ("agents.gepa_terminus2:AgentHarness", "agents.baseline_terminus2:AgentHarness")


# --- settings -----------------------------------------------------------------------------------------------------


def test_manifests_keep_order_and_categories_and_reject_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "train.json"
    path.write_text(json.dumps(TRAIN))
    assert manifest_categories(path) == (
        ("git-multibranch", "software-engineering"),
        ("fix-git", "software-engineering"),
        ("crack-7z-hash", "security"),
    )
    path.write_text(json.dumps(["fix-git", "fix-git"]))
    with pytest.raises(ValueError, match="duplicate"):
        manifest_categories(path)
    path.write_text(json.dumps(["Not A Task"]))
    with pytest.raises(ValueError, match="task names"):
        manifest_categories(path)


def test_agent_import_paths_map_to_modules() -> None:
    assert agent_module_path("agents.gepa_terminus2:AgentHarness") == PurePosixPath("agents/gepa_terminus2.py")


def test_settings_resolve_cases_scope_and_defaults(tmp_path: Path) -> None:
    settings = TerminalBench2Settings.from_mapping(_settings(tmp_path), base_dir=tmp_path)
    train, development = settings.load_cases()

    assert [case.case_id for case in train] == ["git-multibranch", "fix-git", "crack-7z-hash"]
    assert train[2].payload["category"] == "security"
    assert [case.case_id for case in development] == ["mteb-retrieve"]
    assert settings.test_case_count == 1
    assert settings.writable_paths == (PROJECT / "agents", PROJECT / "prompt-templates")
    assert settings.agent_import_paths == IMPORT_PATHS
    assert settings.patch_phase_mode == "full_coverage"
    assert settings.harbor_executable == tmp_path / "runtime/.venv/bin/harbor"
    assert settings.terminus2_source == (
        tmp_path / "runtime/.venv/lib/python3.12/site-packages/harbor/agents/terminus_2"
    )
    assert settings.execution_fingerprint.startswith("sha256:")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"azure_config_dir": None}, "requires azure_config_dir"),
        ({"azure_resource": None}, "requires azure_resource"),
        ({"model": "gpt-5.5"}, "azure/ prefix"),
        ({"agent_import_paths": ["agents.missing:AgentHarness"]}, "none of the agent modules"),
        ({"agent_import_paths": ["agents/baseline.py"]}, "module.path:Name"),
        ({"agent_kwargs": {"api_base": "x"}}, "may not override api_base"),
        ({"patch_phase_mode": "random"}, "patch_phase_mode"),
        ({"writable_paths": ["../agents"]}, "must be relative"),
        ({"base_revision": "HEAD"}, "full 40-character commit"),
        ({"surprise": 1}, "unexpected"),
    ],
)
def test_settings_reject_invalid_values(tmp_path: Path, change: dict, message: str) -> None:
    with pytest.raises((ValueError, TypeError), match=message):
        TerminalBench2Settings.from_mapping({**_settings(tmp_path), **change}, base_dir=tmp_path)


def test_settings_reject_overlapping_splits_and_missing_oracles(tmp_path: Path) -> None:
    value = _settings(tmp_path)
    (tmp_path / "dev.json").write_text(json.dumps(["fix-git"]))
    with pytest.raises(ValueError, match="disjoint"):
        TerminalBench2Settings.from_mapping(value, base_dir=tmp_path)

    value = _settings(tmp_path / "second")
    (tmp_path / "second/oracles/fix-git/tests").rmdir()
    (tmp_path / "second/oracles/fix-git").rmdir()
    with pytest.raises(ValueError, match="oracles are missing"):
        TerminalBench2Settings.from_mapping(value, base_dir=tmp_path / "second")


def test_settings_reject_writable_paths_that_gitignore_hides(tmp_path: Path) -> None:
    value = _settings(tmp_path)
    repo = Path(value["source_repo"])
    (repo / ".gitignore").write_text(f"{PROJECT}/agents/\n__pycache__/\n")
    subprocess.run(["git", "add", "-f", ".gitignore"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "ignore"], cwd=repo, check=True
    )
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True)
    with pytest.raises(ValueError, match=f"ignored by .gitignore.*{PROJECT}/agents'"):
        TerminalBench2Settings.from_mapping({**value, "base_revision": head.stdout.strip()}, base_dir=tmp_path)
    # Only the revision's .gitignore counts: the seed revision, without it, is accepted.
    TerminalBench2Settings.from_mapping(value, base_dir=tmp_path)


# --- Harbor runs ----------------------------------------------------------------------------------------------------


def test_harbor_command_matches_the_pre_v3_invocation_for_one_task(tmp_path: Path) -> None:
    command = _runner(tmp_path).command(task_id="fix-git", jobs_dir=tmp_path / "jobs", agent_import_path="a.b:C")

    assert command[1:] == [
        "run",
        "--agent-import-path",
        "a.b:C",
        "-d",
        "terminal-bench@2.0",
        "-m",
        "azure/gpt-5.5-20260424",
        "-e",
        "docker",
        "-n",
        "1",
        "--n-attempts",
        "1",
        "--agent-setup-timeout-multiplier",
        "10",
        "--ak",
        "api_base=https://llm.example/openai/",
        "--no-delete",
        "--ak",
        "reasoning_effort=xhigh",
        "-i",
        "fix-git",
        "--job-name",
        "run",
        "--jobs-dir",
        str(tmp_path / "jobs"),
    ]


def test_harbor_environment_scrubs_credentials_and_wraps_the_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("COPILOT_API_KEY", "OPENAI_API_KEY", "AZURE_CONFIG_DIR", "GITHUB_TOKEN_PASSWORD", "MY_SECRET"):
        monkeypatch.setenv(name, "leak")
    monkeypatch.setenv("PYTHONPATH", "/existing")
    attempt = tmp_path / "attempt"
    environment, import_path = _runner(tmp_path).environment(
        project_dir=tmp_path / "project", attempt_dir=attempt, candidate_import_path="agents.x:AgentHarness"
    )

    assert "leak" not in environment.values()
    assert import_path == "agent_snapshot.azure_token_wrapper:AgentHarness"
    assert environment["TBENCH_CANDIDATE_IMPORT_PATH"] == "agents.x:AgentHarness"
    assert environment["PYTHONPATH"].split(os.pathsep) == [str(attempt), str(tmp_path / "project"), "/existing"]
    assert environment["TB2_AGENT_MODEL"] == "gpt-5.5-20260424"
    assert environment["TB2_AGENT_AZURE_CONFIG_DIR"] == str(tmp_path / "azure")
    assert environment["TB2_AGENT_REASONING_EFFORT"] == "xhigh"
    assert sorted(path.name for path in (attempt / "agent_snapshot").iterdir()) == [
        "__init__.py",
        "azure_auth.py",
        "azure_token_wrapper.py",
        "cancellation.py",
    ]


@pytest.mark.parametrize(
    ("key", "secret"),
    [
        ("api_key", True),
        ("apiKey", True),
        ("AZURE_API_KEY", True),
        ("auth-token", True),
        ("access_token", True),
        ("client_secret", True),
        ("password", True),
        ("credentials", True),
        ("max_tokens", False),
        ("reasoning_effort", False),
        ("temperature", False),
        ("tokenizer", False),
        ("keyboard_layout", False),
    ],
)
def test_secret_agent_kwargs_are_recognised_by_their_words(key: str, secret: bool) -> None:
    assert is_secret_kwarg(key) is secret
    assert redact_agent_kwargs({key: "value"}) == {key: "<redacted>" if secret else "value"}


def test_harbor_log_redacts_secret_agent_kwargs_but_harbor_gets_them(tmp_path: Path) -> None:
    harbor = tmp_path / "argv_harbor.py"
    harbor.write_text(
        f"""#!{sys.executable}
import json, os, sys
jobs = sys.argv[sys.argv.index("--jobs-dir") + 1]
json.dump(sys.argv[1:], open(os.path.join(jobs, "argv.json"), "w"))
"""
    )
    harbor.chmod(harbor.stat().st_mode | stat.S_IEXEC)
    runner = _runner(tmp_path, harbor=harbor, agent_kwargs={"reasoning_effort": "xhigh", "api_key": "sk-secret-value"})

    run = runner.run(_request(tmp_path))

    assert "--ak" in json.loads((tmp_path / "attempt/argv.json").read_text())
    assert "api_key=sk-secret-value" in json.loads((tmp_path / "attempt/argv.json").read_text())
    logged = run.log_path.read_text().splitlines()[0]
    assert "api_key=<redacted>" in logged and "reasoning_effort=xhigh" in logged
    assert "sk-secret-value" not in run.log_path.read_text()


def test_api_key_mode_loads_the_candidate_directly(tmp_path: Path) -> None:
    runner = _runner(tmp_path, auth_mode="api_key", api_key="sk-test")
    environment, import_path = runner.environment(
        project_dir=tmp_path / "project", attempt_dir=tmp_path / "attempt", candidate_import_path="agents.x:A"
    )
    assert import_path == "agents.x:A"
    assert environment["OPENAI_API_KEY"] == "sk-test"
    assert not (tmp_path / "attempt/agent_snapshot").exists()


def test_the_azure_token_resource_has_no_default(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires azure_resource"):
        _runner(tmp_path, azure_resource=None)
    assert _runner(tmp_path, auth_mode="api_key", azure_resource=None).azure_resource is None
    settings = {key: value for key, value in _settings(tmp_path).items() if key != "azure_resource"}
    resolved = TerminalBench2Settings.from_mapping(
        {**settings, "auth_mode": "api_key", "azure_config_dir": None, "model": "openai/gpt-5.5"}, base_dir=tmp_path
    )
    assert resolved.azure_resource is None


def test_harbor_runs_one_trial_per_job_from_the_project_directory(tmp_path: Path) -> None:
    harbor = _fake_harbor(tmp_path, reward=1.0)
    run = _runner(tmp_path, harbor=harbor).run(_request(tmp_path))

    assert run.return_code == 0 and not run.timed_out
    assert run.trial_dir == tmp_path / "attempt/run/fix-git__abc123"
    assert json.loads((run.trial_dir / "seen.json").read_text())["cwd"] == str(tmp_path / "project")
    assert trial_outcome(json.loads((run.trial_dir / "result.json").read_text())).score == 1.0
    assert detect_infrastructure_failure(run, json.loads((run.trial_dir / "result.json").read_text())) is None


def test_a_hung_harbor_job_is_killed_and_reported(tmp_path: Path) -> None:
    harbor = _fake_harbor(tmp_path, reward=1.0, sleep=30)
    run = _runner(tmp_path, harbor=harbor, task_timeout_seconds=1).run(_request(tmp_path))

    assert run.timed_out and run.return_code == -1
    assert detect_infrastructure_failure(run, None) == {
        "reason": "harbor_timeout",
        "detail": f"Harbor did not finish; see {run.log_path}",
    }


async def _agent_that_swallows_cancellations(log: list[str], *, swallow: int, give_up_after: float = 5.0) -> str:
    """Like litellm's Azure client under Terminus-2's retries: a cancellation becomes an ordinary, retried error."""
    loop = asyncio.get_running_loop()
    stop_at = loop.time() + give_up_after
    while loop.time() < stop_at:
        try:
            await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            if len(log) >= swallow:
                log.append("stopped")
                raise
            log.append("swallowed")
    return "finished"


def test_without_redelivery_harbor_loses_a_swallowed_agent_timeout() -> None:
    log: list[str] = []

    async def main() -> str:
        return await asyncio.wait_for(_agent_that_swallows_cancellations(log, swallow=1, give_up_after=0.3), 0.05)

    assert asyncio.run(main()) == "finished"
    assert log == ["swallowed"]


def test_the_wrapper_redelivers_a_swallowed_agent_timeout() -> None:
    log: list[str] = []

    async def main() -> None:
        agent = _agent_that_swallows_cancellations(log, swallow=2)
        await asyncio.wait_for(run_cancellable(agent, interval=0.05, limit=5.0), 0.05)

    with pytest.raises(TimeoutError):
        asyncio.run(main())
    assert log == ["swallowed", "swallowed", "stopped"]


def test_redelivery_is_bounded_and_passes_results_through() -> None:
    log: list[str] = []

    async def main() -> float:
        loop = asyncio.get_running_loop()
        started = loop.time()
        agent = _agent_that_swallows_cancellations(log, swallow=10_000, give_up_after=1.5)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(run_cancellable(agent, interval=0.05, limit=0.2), 0.05)
        return loop.time() - started

    assert asyncio.run(main()) < 1.0

    async def value() -> int:
        return 7

    async def error() -> None:
        raise ValueError("agent error")

    assert asyncio.run(run_cancellable(value())) == 7
    with pytest.raises(ValueError, match="agent error"):
        asyncio.run(run_cancellable(error()))


def test_trial_outcome_is_binary_and_carries_usage() -> None:
    outcome = trial_outcome(
        {
            "verifier_result": {"rewards": {"reward": 0.0}},
            "agent_result": {
                "n_input_tokens": 100,
                "n_cache_tokens": 40,
                "n_output_tokens": 7,
                "cost_usd": 0.5,
                "metadata": {"n_episodes": 3},
            },
        }
    )
    assert (outcome.score, outcome.reward, outcome.input_tokens, outcome.cached_input_tokens) == (0.0, 0.0, 100, 40)
    assert (outcome.output_tokens, outcome.cost_usd, outcome.episodes) == (7, 0.5, 3)
    assert trial_outcome({"verifier_result": None}).score == 0.0
    assert trial_outcome({"verifier_result": {"rewards": {"reward": 0.5}}}).score == 1.0


@pytest.mark.parametrize("exception", ["AgentTimeoutError", "VerifierTimeoutError", "RuntimeError", ""])
def test_trial_exceptions_are_task_failures(tmp_path: Path, exception: str) -> None:
    run = _harbor_run(tmp_path)
    result = {"task_name": "fix-git", "exception_info": {"exception_type": exception} if exception else None}
    assert detect_infrastructure_failure(run, result) is None


@pytest.mark.parametrize("exception", ["RateLimitError", "AuthenticationError", "APIConnectionError"])
def test_provider_exceptions_are_infrastructure(tmp_path: Path, exception: str) -> None:
    run = _harbor_run(tmp_path)
    result = {"exception_info": {"exception_type": exception, "exception_message": "boom"}}
    assert detect_infrastructure_failure(run, result) == {"reason": "provider_error", "detail": f"{exception}: boom"}


def test_unreadable_or_failed_jobs_are_infrastructure(tmp_path: Path) -> None:
    missing = _harbor_run(tmp_path, trial=False)
    assert detect_infrastructure_failure(missing, None)["reason"] == "missing_result"
    invalid = _harbor_run(tmp_path)
    (invalid.trial_dir / "result.json").write_text("{")
    assert detect_infrastructure_failure(invalid, None)["reason"] == "invalid_result"
    failed = _harbor_run(tmp_path, return_code=1)
    assert detect_infrastructure_failure(failed, {})["reason"] == "harbor_exit"
    wrong = _harbor_run(tmp_path)
    assert detect_infrastructure_failure(wrong, {"task_name": "other"})["reason"] == "wrong_task"


def test_host_failures_are_recognised_only_behind_unclean_jobs(tmp_path: Path) -> None:
    docker = "Cannot connect to the Docker daemon at unix:///var/run/docker.sock"
    missing = _harbor_run(tmp_path, trial=False)
    missing.log_path.write_text(f"RuntimeError: {docker}\n")
    assert detect_infrastructure_failure(missing, None)["reason"] == "host_environment_failure"
    full = _harbor_run(tmp_path, return_code=1)
    full.log_path.write_text("OSError: [Errno 28] No space left on device\n")
    assert detect_infrastructure_failure(full, {})["reason"] == "host_environment_failure"
    trial = _harbor_run(tmp_path)
    failed = {"task_name": "fix-git", "exception_info": {"exception_type": "RuntimeError", "exception_message": docker}}
    assert detect_infrastructure_failure(trial, failed)["reason"] == "host_environment_failure"
    # A full disk inside the task container can be the agent's doing, and a clean trial is never a host failure.
    disk = {"task_name": "fix-git", "exception_info": {"exception_message": "No space left on device"}}
    assert detect_infrastructure_failure(_harbor_run(tmp_path), disk) is None
    clean = _harbor_run(tmp_path)
    clean.log_path.write_text("No space left on device\n")
    assert detect_infrastructure_failure(clean, {"task_name": "fix-git"}) is None


def test_a_full_disk_in_the_log_of_a_recorded_trial_is_not_a_host_failure(tmp_path: Path) -> None:
    # Harbor recorded the trial and exited cleanly; the disk-full line in its log (here from the candidate agent's
    # logger) can come from the task container, so the trial's exception stays an ordinary task failure.
    trial = _harbor_run(tmp_path)
    trial.log_path.write_text("WARNING agent: write /app/out.bin failed: No space left on device\n")
    timed_out = {"task_name": "fix-git", "exception_info": {"exception_type": "AgentTimeoutError"}}
    assert detect_infrastructure_failure(trial, timed_out) is None
    # When Harbor itself did not finish (no result, or a non-zero exit), a full disk is still a host failure.
    crashed = _harbor_run(tmp_path, trial=False)
    crashed.log_path.write_text("OSError: [Errno 28] No space left on device\n")
    assert detect_infrastructure_failure(crashed, None)["reason"] == "host_environment_failure"
    # An unreachable Docker daemon is a host failure behind any unclean trial.
    docker = _harbor_run(tmp_path)
    docker.log_path.write_text("RuntimeError: Cannot connect to the Docker daemon at unix:///var/run/docker.sock\n")
    assert detect_infrastructure_failure(docker, timed_out)["reason"] == "host_environment_failure"


def test_two_trials_in_one_job_are_rejected(tmp_path: Path) -> None:
    for name in ("fix-git__a", "fix-git__b"):
        (tmp_path / "run" / name).mkdir(parents=True)
    with pytest.raises(RuntimeError, match="one attempt per job"):
        find_trial_dir(tmp_path / "run", "fix-git")


# --- evaluation and evidence ----------------------------------------------------------------------------------------


def test_evaluation_scores_binary_rewards_and_records_usage(tmp_path: Path) -> None:
    runner = _FakeRunner({"git-multibranch": [1.0], "fix-git": [0.0], "crack-7z-hash": ["AgentTimeoutError"]})
    evaluation, store = _evaluate(tmp_path, runner, ["git-multibranch", "fix-git", "crack-7z-hash"])

    by_case = {item.case_id: item for item in evaluation.observations}
    assert {case: (item.disposition, item.score) for case, item in by_case.items()} == {
        "git-multibranch": ("success", 1.0),
        "fix-git": ("task_failure", 0.0),
        "crack-7z-hash": ("task_failure", 0.0),
    }
    assert by_case["crack-7z-hash"].metadata["exception_type"] == "AgentTimeoutError"
    assert runner.import_paths == {"agents.baseline_terminus2:AgentHarness"}
    usage = store.events_of_type("ModelUsageObserved")
    assert len(usage) == 3 and all(event.payload["usage"]["role"] == "task_agent" for event in usage)


def test_infrastructure_failures_are_retried_then_recorded_as_execution_errors(tmp_path: Path) -> None:
    runner = _FakeRunner({"fix-git": ["missing", 1.0], "crack-7z-hash": ["provider", "provider"]})
    evaluation, store = _evaluate(tmp_path, runner, ["fix-git", "crack-7z-hash"], retries=1)

    by_case = {item.case_id: item for item in evaluation.observations}
    assert (by_case["fix-git"].disposition, by_case["fix-git"].attempts) == ("success", 2)
    assert (by_case["crack-7z-hash"].disposition, by_case["crack-7z-hash"].score) == ("execution_error", None)
    assert by_case["crack-7z-hash"].metadata["infrastructure_failure"] == "provider_error"
    assert len(store.events_of_type("EvaluationAttemptFailed")) == 2


def test_host_failures_stop_the_run_after_their_retries(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="host environment failed for fix-git after 2 attempts"):
        _evaluate(tmp_path, _FakeRunner({"fix-git": ["docker", "docker"]}), ["fix-git"], retries=1)
    store = LocalRunStore(run_dir=tmp_path / "run", run_id="run")
    failed = [event.payload["error_kind"] for event in store.events_of_type("EvaluationAttemptFailed")]
    assert failed == ["host_environment_failure"] * 2


def test_a_fatal_failure_waits_for_running_jobs_before_releasing_the_worktree(tmp_path: Path) -> None:
    import threading
    import time

    events: list[str] = []
    lock = threading.Lock()

    class SlowRunner(_FakeRunner):
        def run(self, request: HarborRunRequest) -> HarborRun:
            if request.task_id == "git-multibranch":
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

    runner = SlowRunner({"fix-git": ["docker"], "git-multibranch": [1.0], "crack-7z-hash": [1.0]})
    with pytest.raises(RuntimeError, match="host environment failed for fix-git"):
        _evaluate(tmp_path, runner, ["fix-git", "git-multibranch", "crack-7z-hash"], harness=ReleaseRecordingHarness)

    # The running job finished and was recorded before release; the queued task never started.
    assert events == ["finished:fix-git", "finished:git-multibranch", "released"]
    assert sorted(runner.calls) == ["fix-git", "git-multibranch"]
    store = LocalRunStore(run_dir=tmp_path / "run", run_id="run")
    completed = [event.payload["case_id"] for event in store.events_of_type("EvaluationAttemptCompleted")]
    assert completed == ["git-multibranch"]
    assert [event.payload["case_id"] for event in store.events_of_type("EvaluationAttemptFailed")] == ["fix-git"]


def test_a_fatal_failure_stops_other_tasks_retrying(tmp_path: Path) -> None:
    import time

    class SlowRunner(_FakeRunner):
        def run(self, request: HarborRunRequest) -> HarborRun:
            if request.task_id == "git-multibranch" and not any(call == "git-multibranch" for call in self.calls):
                # Still running when fix-git fails for the second time, after its one-second backoff.
                time.sleep(1.5)
            return super().run(request)

    runner = SlowRunner({"fix-git": ["docker", "docker"], "git-multibranch": ["provider", 1.0]})
    with pytest.raises(RuntimeError, match="host environment failed for fix-git after 2 attempts"):
        _evaluate(tmp_path, runner, ["fix-git", "git-multibranch"], retries=1)
    assert sorted(runner.calls) == ["fix-git", "fix-git", "git-multibranch"]
    store = LocalRunStore(run_dir=tmp_path / "run", run_id="run")
    failed = sorted(event.payload["case_id"] for event in store.events_of_type("EvaluationAttemptFailed"))
    assert failed == ["fix-git", "fix-git", "git-multibranch"]


def test_the_retry_budget_survives_a_resume(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        _evaluate(tmp_path, _FakeRunner({"fix-git": ["docker", "docker"]}), ["fix-git"], retries=1)
    # The failures before the resume used the whole budget: one more failure is final.
    again = _FakeRunner({"fix-git": ["provider", 1.0]})
    evaluation, _ = _evaluate(tmp_path, again, ["fix-git"], retries=1, fresh=False)
    assert again.calls == ["fix-git"]
    assert (evaluation.observations[0].disposition, evaluation.observations[0].attempts) == ("execution_error", 3)


def test_completed_attempts_are_reused_on_resume(tmp_path: Path) -> None:
    _evaluate(tmp_path, _FakeRunner({"fix-git": [1.0]}), ["fix-git"])
    again = _FakeRunner({})
    evaluation, _ = _evaluate(tmp_path, again, ["fix-git"], fresh=False)
    assert again.calls == [] and evaluation.observations[0].score == 1.0


def test_a_candidate_agent_module_takes_precedence_over_the_baseline(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / "agents").mkdir(parents=True)
    (project / "agents/baseline_terminus2.py").write_text(BASELINE)
    assert resolve_agent_import_path(project, IMPORT_PATHS) == "agents.baseline_terminus2:AgentHarness"
    (project / "agents/gepa_terminus2.py").write_text(BASELINE)
    assert resolve_agent_import_path(project, IMPORT_PATHS) == "agents.gepa_terminus2:AgentHarness"
    with pytest.raises(FileNotFoundError):
        resolve_agent_import_path(tmp_path / "empty", IMPORT_PATHS)


def test_evidence_exposes_traces_oracles_and_definitions_for_training_only(tmp_path: Path) -> None:
    runner = _FakeRunner({"fix-git": [0.0]})
    evaluation, store = _evaluate(tmp_path, runner, ["fix-git"])
    (tmp_path / "oracles/fix-git/tests").mkdir(parents=True)
    (tmp_path / "oracles/fix-git/tests/test_outputs.py").write_text("def test(): pass\n")
    (tmp_path / "oracles/dev-task").mkdir(parents=True)
    (tmp_path / "cache/abc/fix-git").mkdir(parents=True)
    (tmp_path / "cache/abc/fix-git/task.toml").write_text("[verifier]\n")
    (tmp_path / "cache/abc/dev-task").mkdir(parents=True)
    builder = TerminalBench2EvidenceBuilder(
        store=store, task_oracle_source=tmp_path / "oracles", harbor_task_cache=tmp_path / "cache"
    )

    artifact = builder.build(evaluation)
    evidence = store.read_json(artifact.uri)
    record = evidence["case_records"][0]
    assert (record["case_id"], record["status"]) == ("fix-git", "failed")
    # The batch task's oracle is copied next to the evidence and its Harbor definition inside the run, so the session
    # never learns the shared directories, which also hold development and test tasks.
    oracle = Path(record["task_oracle"])
    assert oracle == (store.run_dir / artifact.uri).parent / "task-oracles/fix-git"
    assert (oracle / "tests/test_outputs.py").read_text() == "def test(): pass\n"
    assert sorted(path.name for path in oracle.parent.iterdir()) == ["fix-git"]
    definition = Path(record["task_definition"])
    assert definition == store.run_dir / "task_cache/fix-git"
    assert not definition.is_symlink() and (definition / "task.toml").read_text() == "[verifier]\n"
    assert sorted(path.name for path in definition.parent.iterdir()) == ["fix-git"]
    assert str(tmp_path / "oracles") not in json.dumps(evidence)
    assert str(tmp_path / "cache") not in json.dumps(evidence)
    assert record["instruction"] == "Fix the repository."
    # Building again (a resumed iteration) reuses the copies; a link left by an older run is replaced by a copy.
    assert store.read_json(builder.build(evaluation).uri) == evidence
    shutil.rmtree(definition)
    definition.symlink_to(tmp_path / "cache/abc/fix-git", target_is_directory=True)
    assert store.read_json(builder.build(evaluation).uri) == evidence
    assert not definition.is_symlink() and (definition / "task.toml").is_file()
    run = record["runs"][0]
    assert run["verifier_output_tail"] == "1 failed\n"
    assert Path(run["files"]["trial"]).is_absolute() and Path(run["files"]["result"]).is_file()

    development = SimpleNamespace(split="development")
    with pytest.raises(ValueError, match="training evaluations only"):
        builder.build(development)


def test_private_task_copies_leave_out_symlinks_that_leave_the_task(tmp_path: Path) -> None:
    runner = _FakeRunner({"fix-git": [0.0]})
    evaluation, store = _evaluate(tmp_path, runner, ["fix-git"])
    oracle_source = tmp_path / "oracles/fix-git"
    (oracle_source / "tests").mkdir(parents=True)
    (oracle_source / "tests/test_outputs.py").write_text("def test(): pass\n")
    (tmp_path / "oracles/dev-task").mkdir(parents=True)
    (tmp_path / "oracles/dev-task/solution.sh").write_text("secret\n")
    (oracle_source / "inside.py").symlink_to("tests/test_outputs.py")
    (oracle_source / "sibling").symlink_to("../dev-task", target_is_directory=True)
    (oracle_source / "tests/absolute.sh").symlink_to(tmp_path / "oracles/dev-task/solution.sh")
    builder = TerminalBench2EvidenceBuilder(store=store, task_oracle_source=tmp_path / "oracles", harbor_task_cache=None)

    record = store.read_json(builder.build(evaluation).uri)["case_records"][0]

    oracle = Path(record["task_oracle"])
    assert sorted(path.relative_to(oracle).as_posix() for path in oracle.rglob("*")) == [
        "inside.py",
        "tests",
        "tests/test_outputs.py",
    ]
    assert (oracle / "inside.py").is_symlink() and (oracle / "inside.py").read_text() == "def test(): pass\n"


# --- verification ---------------------------------------------------------------------------------------------------


def test_verifier_accepts_a_terminus2_agent(tmp_path: Path) -> None:
    workspace = _verification_workspace(tmp_path)
    verdict = _verifier()(_verification(workspace, [PROJECT / "agents/baseline_terminus2.py"]))
    assert verdict.accepted, verdict.summary
    assert not list(workspace.rglob("__pycache__"))


def test_verifier_rejects_a_syntax_error(tmp_path: Path) -> None:
    workspace = _verification_workspace(tmp_path)
    (workspace / PROJECT / "agents/gepa_terminus2.py").write_text("def broken(:\n")
    verdict = _verifier()(_verification(workspace, [PROJECT / "agents/gepa_terminus2.py"]))
    assert (verdict.accepted, verdict.check) == (False, "python_compile")


def test_verifier_rejects_an_agent_that_is_not_terminus2(tmp_path: Path) -> None:
    workspace = _verification_workspace(tmp_path)
    (workspace / PROJECT / "agents/gepa_terminus2.py").write_text("class AgentHarness:\n    pass\n")
    verdict = _verifier()(_verification(workspace, [PROJECT / "agents/gepa_terminus2.py"]))
    assert (verdict.accepted, verdict.check) == (False, "agent_import")
    assert "not a subclass" in verdict.summary


def test_verifier_rejects_an_agent_that_fails_to_import(tmp_path: Path) -> None:
    workspace = _verification_workspace(tmp_path)
    (workspace / PROJECT / "agents/gepa_terminus2.py").write_text("import not_installed_anywhere\n")
    verdict = _verifier()(_verification(workspace, [PROJECT / "agents/gepa_terminus2.py"]))
    assert (verdict.accepted, verdict.check) == (False, "agent_import")


# The Terminal-Bench 2 project directory of a meta-harness checkout whose .venv has Harbor installed.
_REAL_RUNTIME = Path(os.environ.get("AUTOSADDLER_TB2_HARBOR_PROJECT", "/nonexistent"))


@pytest.mark.skipif(
    not (_REAL_RUNTIME / ".venv/bin/python").is_file(), reason="set AUTOSADDLER_TB2_HARBOR_PROJECT to run"
)
def test_verifier_accepts_the_real_baseline_with_harbor(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / PROJECT / "agents").mkdir(parents=True)
    (workspace / PROJECT / "agents/baseline_terminus2.py").write_text(BASELINE)
    verifier = TerminalBench2Verifier(
        python_executable=_REAL_RUNTIME / ".venv/bin/python", project_subdir=PROJECT, agent_import_paths=IMPORT_PATHS
    )
    verdict = verifier(_verification(workspace, [PROJECT / "agents/baseline_terminus2.py"]))
    assert verdict.accepted, verdict.summary


def test_verifier_checks_run_without_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("COPILOT_API_KEY", "OPENAI_API_KEY", "AZURE_CONFIG_DIR", "MY_SECRET"):
        monkeypatch.setenv(name, "leak")
    workspace = _verification_workspace(tmp_path)
    (workspace / PROJECT / "agents/gepa_terminus2.py").write_text(
        "import os\n"
        "leaked = sorted(name for name, value in os.environ.items() if value == 'leak')\n"
        "assert not leaked, f'credentials visible to the candidate: {leaked}'\n"
        "from harbor.agents.terminus_2 import Terminus2\n"
        "AgentHarness = Terminus2\n"
    )
    verdict = _verifier()(_verification(workspace, [PROJECT / "agents/gepa_terminus2.py"]))
    assert verdict.accepted, verdict.summary


# --- prompts and wiring ---------------------------------------------------------------------------------------------


def test_full_coverage_switches_to_steering_after_the_batch_that_covers_training(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pack = _pack(store, "full_coverage")
    for iteration, batch in enumerate((["git-multibranch", "fix-git"], ["crack-7z-hash", "fix-git"])):
        store.append("BatchSampled", f"run:iteration:{iteration}:batch", {"iteration": iteration, "case_ids": batch})
    assert [pack.patch_phase(number) for number in range(3)] == ["capability", "capability", "steering"]
    assert _pack(store, "mixed").patch_phase(0) == "mixed"


def test_diagnosis_session_carries_scope_runtime_evidence_and_phase_skills(tmp_path: Path) -> None:
    store = _store(tmp_path)
    spec = _pack(store, "full_coverage").session("diagnose_patch", _diagnosis_context(store))

    context = json.loads(spec.workspace_files[".autosaddler/session_context.json"])
    assert context["patch_phase"] == "capability"
    assert context["mutation_scope"] == {
        "project_dir": PROJECT.as_posix(),
        "writable_paths": [f"{PROJECT}/agents", f"{PROJECT}/prompt-templates"],
        "agent_import_paths": list(IMPORT_PATHS),
    }
    assert context["runtime"]["default_prompt_template"] == "/opt/terminus_2/templates/terminus-json-plain.txt"
    assert context["runtime"]["python_executable"] == "/opt/harbor/.venv/bin/python"
    assert ".autosaddler/training_evidence.json" in spec.workspace_files
    assert set(spec.skills) == {"history-analysis", "diagnose", "capability-patch", "patch-verification"}
    assert "Terminal-Bench 2.0" in spec.system_context and "Terminus-2" in spec.skills["capability-patch"]
    assert spec.output_schema["properties"]["schema_version"]["const"] == "autosaddler-terminal-bench-2-diagnosis/v1"
    assert spec.mutation_label == "capability"


def test_latest_node_selection_session_prepares_the_harness_with_the_batch_and_candidate_copies(tmp_path: Path) -> None:
    store = _store(tmp_path)
    seed, child = sha256_digest("seed"), sha256_digest("child")
    context = {
        "iteration": 3,
        "selection_mode": "latest_node",
        "candidate_ids": [seed, child],
        "latest_candidate_id": child,
        "train_case_ids": ["fix-git"],
        "candidates": [
            {"candidate_id": seed, "status": "seed", "harness_root": "/runs/x/worktrees/inspect-seed"},
            {"candidate_id": child, "status": "declined", "harness_root": "/runs/x/worktrees/inspect-child"},
        ],
    }
    spec = _pack(store, "mixed").session("select", context)

    rendered = json.loads(spec.workspace_files[".autosaddler/session_context.json"])
    assert rendered["candidates"][1]["harness_root"] == "/runs/x/worktrees/inspect-child"
    assert rendered["runtime"]["python_executable"] == "/opt/harbor/.venv/bin/python"
    assert ".autosaddler/training_evidence.json" not in spec.workspace_files
    assert set(spec.skills) == {"history-analysis", "patch-verification"}
    assert spec.mutation_label == "selection"
    assert "edit_workspace" in spec.capabilities
    assert spec.output_schema["properties"]["parent_candidate_ids"]["items"]["enum"] == [seed, child]
    assert spec.output_schema["required"] == ["schema_version", "parent_candidate_ids", "reasoning"]
    assert "Latest-Node Preparation" in spec.system_context
    assert "Anti-sunk-cost" in spec.task_prompt and "rsync -a --delete" in spec.task_prompt


def test_latest_node_mode_adds_the_overlay_to_every_session_and_rejects_mismatched_kinds(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pack = _pack(store, "mixed")
    diagnosis = pack.session("diagnose_patch", {**_diagnosis_context(store), "selection_mode": "latest_node"})
    default = pack.session("diagnose_patch", _diagnosis_context(store))
    assert "Latest-Node Preparation" in diagnosis.system_context
    assert "Latest-Node Preparation" not in default.system_context
    with pytest.raises(ValueError, match="does not match selection_mode"):
        pack.session("evolve", {"iteration": 1, "candidate_ids": [sha256_digest("seed")], "selection_mode": "latest_node"})
    with pytest.raises(ValueError, match="does not match selection_mode"):
        pack.session("select", {"iteration": 1, "candidate_ids": [sha256_digest("seed")]})


def test_selection_does_not_see_the_batch_and_compositions_are_recorded(tmp_path: Path) -> None:
    store = _store(tmp_path)
    spec = _pack(store, "mixed").session("evolve", {"iteration": 0, "candidate_ids": [sha256_digest("seed")]})
    assert ".autosaddler/training_evidence.json" not in spec.workspace_files
    entity = terminal_bench_2_prompt_composition_entity()
    assert entity["plugin"] == "terminal_bench_2"
    assert set(entity["compositions"]) == {
        "evolve",
        "diagnose_patch.mixed",
        "diagnose_patch.capability",
        "diagnose_patch.steering",
        "reflect",
        "latest_node.select",
        "latest_node.diagnose_patch.mixed",
        "latest_node.diagnose_patch.capability",
        "latest_node.diagnose_patch.steering",
        "latest_node.reflect",
    }


def test_components_wire_the_harness_scope_and_record_the_benchmark(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = _store(tmp_path)
    components = build_terminal_bench_2_components(
        settings=settings, base_dir=tmp_path, run_dir=store.run_dir, store=store, ledger=None
    )

    assert components.name == "terminal_bench_2"
    # The evaluator records the task agent's token usage from each Harbor trial result.
    assert components.selection_session and components.task_agent_usage
    assert components.harness_space.writable_paths == (PROJECT / "agents", PROJECT / "prompt-templates")
    benchmark = components.resolved_entities["resolved/benchmark.json"]
    assert benchmark["harbor_version"] == "0.3.0" and benchmark["model"] == "azure/gpt-5.5-20260424"
    assert set(benchmark["agent_wrapper_sha256"]) == {
        "agent_wrapper/__init__.py",
        "agent_wrapper/azure_auth.py",
        "agent_wrapper/cancellation.py",
        "agent_wrapper/azure_token_wrapper.py",
    }
    assert benchmark["agent_kwargs"] == {"reasoning_effort": "xhigh"}
    dataset = components.resolved_entities["resolved/sources/dataset.json"]
    assert dataset["test"] == {"state": "opaque_to_optimizer", "case_count": 1}
    assert "chess-best-move" not in json.dumps({key: _plain(value) for key, value in components.resolved_entities.items()})


def test_the_recorded_benchmark_redacts_secret_agent_kwargs(tmp_path: Path) -> None:
    settings = {**_settings(tmp_path), "agent_kwargs": {"reasoning_effort": "xhigh", "api_key": "sk-secret-value"}}
    store = _store(tmp_path)
    components = build_terminal_bench_2_components(
        settings=settings, base_dir=tmp_path, run_dir=store.run_dir, store=store, ledger=None
    )

    benchmark = components.resolved_entities["resolved/benchmark.json"]
    assert benchmark["agent_kwargs"] == {"reasoning_effort": "xhigh", "api_key": "<redacted>"}
    assert "sk-secret-value" not in json.dumps({key: _plain(value) for key, value in components.resolved_entities.items()})


# --- helpers --------------------------------------------------------------------------------------------------------


class _FakeRunner:
    """Writes a Harbor-shaped trial per scripted outcome: a reward, an exception name, ``"missing"`` (no result),
    ``"provider"`` (a model-provider exception) or ``"docker"`` (no result because the Docker daemon is down)."""

    def __init__(self, outcomes: dict[str, list]) -> None:
        self.outcomes = {key: list(value) for key, value in outcomes.items()}
        self.calls: list[str] = []
        self.import_paths: set[str] = set()

    def run(self, request: HarborRunRequest) -> HarborRun:
        self.calls.append(request.task_id)
        self.import_paths.add(request.agent_import_path)
        outcome = self.outcomes[request.task_id].pop(0)
        request.attempt_dir.mkdir(parents=True, exist_ok=True)
        log = request.attempt_dir / "harbor.log"
        log.write_text("RuntimeError: Cannot connect to the Docker daemon\n" if outcome == "docker" else "ok\n")
        job_dir = request.attempt_dir / "run"
        trial = job_dir / f"{request.task_id}__x1"
        (trial / "agent/episode-0").mkdir(parents=True)
        (trial / "verifier").mkdir()
        (trial / "agent/episode-0/prompt.txt").write_text(
            "Task Description:\nFix the repository.\nCurrent terminal state:\n$ "
        )
        (trial / "verifier/test-stdout.txt").write_text("1 failed\n")
        if outcome not in ("missing", "docker"):
            exception = None
            reward: float | None = None
            if outcome == "provider":
                exception = {"exception_type": "RateLimitError", "exception_message": "429"}
            elif isinstance(outcome, str):
                exception = {"exception_type": outcome, "exception_message": "timed out"}
                reward = 0.0
            else:
                reward = outcome
            (trial / "result.json").write_text(
                json.dumps(
                    {
                        "task_name": request.task_id,
                        "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
                        "agent_result": {"n_input_tokens": 10, "n_cache_tokens": 4, "n_output_tokens": 2},
                        "exception_info": exception,
                    }
                )
            )
        return HarborRun(
            task_id=request.task_id, job_dir=job_dir, trial_dir=trial, log_path=log, return_code=0, timed_out=False
        )


class _FakeHarness:
    def __init__(self, root: Path) -> None:
        self.root = root

    def materialize(self, candidate: Candidate, purpose: str) -> MaterializedHarness:
        worktree = self.root / f"{purpose}-{candidate.candidate_id.removeprefix('sha256:')[:8]}"
        agents = worktree / PROJECT / "agents"
        agents.mkdir(parents=True, exist_ok=True)
        (agents / "baseline_terminus2.py").write_text(BASELINE)
        return MaterializedHarness(root=worktree, candidate_id=candidate.candidate_id, release=lambda: None)


def _evaluate(tmp_path: Path, runner, case_ids, *, retries: int = 0, fresh: bool = True, harness=None):
    store = _store(tmp_path) if fresh else LocalRunStore(run_dir=tmp_path / "run", run_id="run")
    evaluator = TerminalBench2Evaluator(
        harness_space=(harness or _FakeHarness)(tmp_path / "worktrees"),
        runner=runner,
        project_subdir=PROJECT,
        agent_import_paths=IMPORT_PATHS,
        model="azure/gpt-5.5-20260424",
        train_max_concurrent=2,
        development_max_concurrent=2,
        infrastructure_retries=retries,
        rate_limit_backoff_seconds=0.0,
        rate_limit_backoff_jitter_seconds=0.0,
        evaluator_fingerprint="terminal_bench_2/test",
        artifact_root=store.run_dir,
    )
    candidate = Candidate(
        candidate_id=sha256_digest("seed"), parent_ids=(), space="git", artifact=ArtifactRef(uri="c", kind="git-tree")
    )
    cases = [Case(case_id=case_id, split="train", payload={"category": "x"}) for case_id in case_ids]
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


def _plain(value):
    """Frozen mappings and tuples as plain JSON values."""
    if isinstance(value, str):
        return value
    if hasattr(value, "items"):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _runner(tmp_path: Path, *, harbor: Path | None = None, **overrides) -> HarborRunner:
    (tmp_path / "azure").mkdir(exist_ok=True)
    options = {
        "harbor_executable": harbor or tmp_path / "harbor",
        "dataset": "terminal-bench@2.0",
        "model": "azure/gpt-5.5-20260424",
        "api_base": "https://llm.example/openai/",
        "api_version": "2025-04-01-preview",
        "auth_mode": "azure_cli_helper",
        "api_key": "EMPTY",
        "azure_config_dir": tmp_path / "azure",
        "azure_resource": "api://resource",
        "token_helper_ttl_ms": 1000,
        "agent_kwargs": {"reasoning_effort": "xhigh"},
        "agent_setup_timeout_multiplier": 10.0,
        "delete_environment": False,
        "task_timeout_seconds": 60,
    }
    options.update(overrides)
    return HarborRunner(**options)


def _fake_harbor(tmp_path: Path, *, reward: float, sleep: int = 0) -> Path:
    """A ``harbor`` stand-in that writes one trial under ``--jobs-dir/run`` and records its working directory."""
    script = tmp_path / "fake_harbor.py"
    script.write_text(
        f"""#!{sys.executable}
import json, os, sys, time
args = sys.argv[1:]
jobs = args[args.index("--jobs-dir") + 1]
task = args[args.index("-i") + 1]
time.sleep({sleep})
trial = os.path.join(jobs, "run", task + "__abc123")
os.makedirs(trial)
json.dump({{"cwd": os.getcwd()}}, open(os.path.join(trial, "seen.json"), "w"))
json.dump({{"task_name": task, "verifier_result": {{"rewards": {{"reward": {reward}}}}}}},
          open(os.path.join(trial, "result.json"), "w"))
"""
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def _request(tmp_path: Path) -> HarborRunRequest:
    (tmp_path / "project").mkdir(exist_ok=True)
    return HarborRunRequest(
        task_id="fix-git",
        attempt_dir=tmp_path / "attempt",
        project_dir=tmp_path / "project",
        agent_import_path="agents.baseline_terminus2:AgentHarness",
    )


def _harbor_run(tmp_path: Path, *, trial: bool = True, return_code: int = 0) -> HarborRun:
    job = tmp_path / f"job-{len(list(tmp_path.glob('job-*')))}"
    trial_dir = job / "fix-git__x"
    if trial:
        trial_dir.mkdir(parents=True)
    job.mkdir(exist_ok=True)
    return HarborRun(
        task_id="fix-git",
        job_dir=job,
        trial_dir=trial_dir if trial else None,
        log_path=job / "harbor.log",
        return_code=return_code,
        timed_out=False,
    )


def _verification_workspace(tmp_path: Path) -> Path:
    """A project with a stub ``harbor`` package, so the import check runs with this interpreter."""
    workspace = tmp_path / "workspace"
    project = workspace / PROJECT
    (project / "agents").mkdir(parents=True)
    (project / "agents/__init__.py").write_text("")
    (project / "agents/baseline_terminus2.py").write_text(BASELINE)
    stub = project / "harbor/agents/terminus_2"
    stub.mkdir(parents=True)
    (project / "harbor/__init__.py").write_text("")
    (project / "harbor/agents/__init__.py").write_text("")
    (stub / "__init__.py").write_text("class Terminus2:\n    pass\n")
    return workspace


def _verifier() -> TerminalBench2Verifier:
    return TerminalBench2Verifier(
        python_executable=Path(sys.executable), project_subdir=PROJECT, agent_import_paths=IMPORT_PATHS
    )


def _verification(workspace: Path, changed: list[PurePosixPath]) -> GitVerificationContext:
    parent = Candidate(
        candidate_id=sha256_digest("seed"), parent_ids=(), space="git", artifact=ArtifactRef(uri="c", kind="git-tree")
    )
    return GitVerificationContext(
        parent=parent, workspace=workspace, changed_paths=tuple(changed), patch_label="capability"
    )


def _settings(tmp_path: Path) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    repo = tmp_path / "harness"
    (repo / PROJECT / "agents").mkdir(parents=True)
    (repo / PROJECT / "agents/baseline_terminus2.py").write_text(BASELINE)
    (repo / PROJECT / "prompt-templates").mkdir()
    (repo / PROJECT / "prompt-templates/.gitkeep").write_text("")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "seed"], cwd=repo, check=True
    )
    runtime = tmp_path / "runtime"
    (runtime / ".venv/bin").mkdir(parents=True)
    (runtime / ".venv/bin/harbor").write_text("#!/bin/sh\n")
    site = runtime / ".venv/lib/python3.12/site-packages"
    (site / "harbor/agents/terminus_2").mkdir(parents=True)
    (site / "harbor-0.3.0.dist-info").mkdir()
    (site / "harbor-0.3.0.dist-info/METADATA").write_text("Name: harbor\nVersion: 0.3.0\n")
    for case_id in [item for items in TRAIN.values() for item in items]:
        (tmp_path / "oracles" / case_id / "tests").mkdir(parents=True)
    (tmp_path / "azure").mkdir(exist_ok=True)
    for name, ids in (("train", TRAIN), ("dev", DEV), ("test", TEST)):
        (tmp_path / f"{name}.json").write_text(json.dumps(ids))
    return {
        "source_repo": str(repo),
        "base_revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip(),
        "runtime_project_dir": "runtime",
        "train_manifest": "train.json",
        "development_manifest": "dev.json",
        "test_manifest": "test.json",
        "task_oracle_source": "oracles",
        "azure_config_dir": "azure",
        "azure_resource": "api://resource",
        "model": "azure/gpt-5.5-20260424",
        "api_base": "https://llm.example/openai/",
    }


def _store(tmp_path: Path) -> LocalRunStore:
    store = LocalRunStore(run_dir=tmp_path / "run", run_id="run")
    store.initialize(
        resolved_config={"schema_version": "autosaddler/v3"},
        resolved_entities={"resolved/component_graph.json": {"scenario": "terminal_bench_2"}},
    )
    return store


def _pack(store: LocalRunStore, mode: str) -> TerminalBench2PromptPack:
    return TerminalBench2PromptPack(
        store=store,
        project_subdir=PROJECT,
        writable_paths=(PROJECT / "agents", PROJECT / "prompt-templates"),
        agent_import_paths=IMPORT_PATHS,
        terminus2_source=Path("/opt/terminus_2"),
        python_executable=Path("/opt/harbor/.venv/bin/python"),
        train_case_ids=[item for items in TRAIN.values() for item in items],
        patch_phase_mode=mode,
        capability_phase_max_iterations=0,
    )


def _diagnosis_context(store: LocalRunStore) -> dict:
    evidence = store.write_json(
        "evidence/one/evidence.json",
        {"schema_version": "autosaddler-terminal-bench-2-evidence/v1", "case_records": []},
        kind="terminal-bench-2-training-evidence",
    )
    return {
        "iteration": 0,
        "candidate_ids": [sha256_digest("seed")],
        "train_case_ids": ["fix-git"],
        "evidence": {"uri": evidence.uri, "kind": evidence.kind, "sha256": evidence.sha256, "bytes": evidence.bytes},
    }
