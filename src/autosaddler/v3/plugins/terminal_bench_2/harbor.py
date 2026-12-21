"""Run one Terminal-Bench 2.0 task through Harbor against a candidate harness.

Ported from the pre-V3 AutoSaddler adapter (``TerminalBenchAdapter._run_harbor`` and its result parsing). The
adapter ran one Harbor job per batch; here each task is its own single-trial Harbor job, so every task attempt is
recorded, retried and resumed on its own. Harbor writes ``<jobs-dir>/run/<task>__<trial>/`` with ``result.json``,
``agent/`` (episode prompts and responses, ``trajectory.json``, the tmux pane) and ``verifier/`` (reward and test
output).

The candidate's ``AgentHarness`` runs inside Harbor's Python environment. With ``azure_cli_helper`` auth, a copy of
``agent_wrapper`` placed next to the run subclasses the candidate agent to add a refreshable Azure CLI token, exactly
as the pre-V3 adapter did. Credentials of the optimizer and the host are removed from Harbor's environment.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from autosaddler.v3.core.domain import sha256_digest

logger = logging.getLogger(__name__)

JOB_NAME = "run"
SNAPSHOT_PACKAGE = "agent_snapshot"
_WRAPPER_IMPORT_PATH = f"{SNAPSHOT_PACKAGE}.azure_token_wrapper:AgentHarness"
_WRAPPER_SOURCE = Path(__file__).parent / "agent_wrapper"
WRAPPER_FILES = ("__init__.py", "azure_auth.py", "azure_token_wrapper.py", "cancellation.py")
_SENSITIVE_PREFIXES = ("COPILOT_", "PROPOSER_", "ANTHROPIC_", "AWS_", "GOOGLE_")
_SENSITIVE_NAMES = frozenset(
    {
        "AUTHORIZATION",
        "HTTP_AUTHORIZATION",
        "AZURE_AD_TOKEN",
        "AZURE_API_KEY",
        "AZURE_CONFIG_DIR",
        "GIT_ASKPASS",
        "GIT_SSH_COMMAND",
        "KUBECONFIG",
        "NETRC",
        "OPENAI_API_KEY",
        "OPENAI_API_BASE",
        "SSH_AUTH_SOCK",
        "SSH_AGENT_PID",
    }
)
_SENSITIVE_SUFFIXES = (
    "_API_KEY",
    "_AUTH_TOKEN",
    "_BEARER_TOKEN",
    "_ACCESS_TOKEN",
    "_PASSWORD",
    "_SECRET",
    "_AZURE_CONFIG_DIR",
)
# Words that mark an agent kwarg as a secret: its value is replaced by REDACTED wherever the kwargs are recorded or
# logged (``resolved/benchmark.json`` and the command line in ``harbor.log``); Harbor still receives the real value.
# A key is split into lower-case words at non-alphanumerics and camelCase boundaries, so ``api_key``, ``apiKey``,
# ``auth-token`` and ``client_secret`` are secrets while ``max_tokens`` and ``reasoning_effort`` are not.
_SECRET_KWARG_WORDS = frozenset(
    {"key", "apikey", "token", "secret", "password", "passwd", "credential", "credentials", "auth", "authorization"}
)
REDACTED = "<redacted>"
# Exceptions raised by the model client: the provider failed, not the agent. Harbor records them in
# ``exception_info`` like any other trial exception.
PROVIDER_EXCEPTIONS = frozenset(
    {
        "AuthenticationError",
        "PermissionDeniedError",
        "RateLimitError",
        "APIConnectionError",
        "APITimeoutError",
        "ServiceUnavailableError",
        "InternalServerError",
        "BadGatewayError",
    }
)
# Failures of the host rather than of one task: they would fail every task alike, so an evaluation that still has
# them after its retries stops the run instead of recording results.
FATAL_INFRASTRUCTURE_REASONS = frozenset({"host_environment_failure"})
_DOCKER_UNAVAILABLE = re.compile(r"(?i)Cannot connect to the Docker daemon")
_DISK_FULL = re.compile(r"(?i)No space left on device")


@dataclass(frozen=True, slots=True)
class HarborRunRequest:
    task_id: str
    attempt_dir: Path
    project_dir: Path
    agent_import_path: str


@dataclass(frozen=True, slots=True)
class HarborRun:
    """Where one Harbor job left its output. ``trial_dir`` is ``None`` when Harbor wrote no trial."""

    task_id: str
    job_dir: Path
    trial_dir: Path | None
    log_path: Path
    return_code: int
    timed_out: bool


def is_secret_kwarg(key: str) -> bool:
    words = re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).lower())
    return any(word in _SECRET_KWARG_WORDS for word in words)


def redact_agent_kwargs(agent_kwargs: Mapping[str, str]) -> dict[str, str]:
    """``agent_kwargs`` with the value of every secret key (see ``_SECRET_KWARG_WORDS``) replaced by ``REDACTED``."""
    return {key: REDACTED if is_secret_kwarg(key) else value for key, value in agent_kwargs.items()}


def scrubbed_environment() -> dict[str, str]:
    """This process's environment without the optimizer's and the host's credentials.

    Every subprocess that imports candidate code (Harbor, and the verifier's compile and import checks) starts from it.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if name not in _SENSITIVE_NAMES
        and not name.startswith(_SENSITIVE_PREFIXES)
        and not name.endswith(_SENSITIVE_SUFFIXES)
    }


def agent_wrapper_sha256() -> dict[str, str]:
    """Digest of every wrapper file copied into Harbor runs; the wrapper's behavior is part of the evaluation."""
    return {f"agent_wrapper/{name}": sha256_digest((_WRAPPER_SOURCE / name).read_bytes()) for name in WRAPPER_FILES}


class HarborRunner:
    def __init__(
        self,
        *,
        harbor_executable: Path,
        dataset: str,
        model: str,
        api_base: str,
        api_version: str,
        auth_mode: str,
        api_key: str,
        azure_config_dir: Path | None,
        azure_resource: str | None,
        token_helper_ttl_ms: int,
        agent_kwargs: Mapping[str, str],
        agent_setup_timeout_multiplier: float,
        delete_environment: bool,
        task_timeout_seconds: int,
    ) -> None:
        if auth_mode == "azure_cli_helper" and azure_config_dir is None:
            raise ValueError("azure_cli_helper requires azure_config_dir")
        if auth_mode == "azure_cli_helper" and not azure_resource:
            raise ValueError("azure_cli_helper requires azure_resource")
        self.harbor_executable = harbor_executable
        self.dataset = dataset
        self.model = model
        self.api_base = api_base
        self.api_version = api_version
        self.auth_mode = auth_mode
        self.api_key = api_key
        self.azure_config_dir = azure_config_dir
        self.azure_resource = azure_resource
        self.token_helper_ttl_ms = token_helper_ttl_ms
        self.agent_kwargs = dict(agent_kwargs)
        self.agent_setup_timeout_multiplier = agent_setup_timeout_multiplier
        self.delete_environment = delete_environment
        self.task_timeout_seconds = task_timeout_seconds

    def command(self, *, task_id: str, jobs_dir: Path, agent_import_path: str, redact: bool = False) -> list[str]:
        """Harbor's command line; with ``redact``, the values of secret agent kwargs are replaced (for logging)."""
        command = [
            str(self.harbor_executable),
            "run",
            "--agent-import-path",
            agent_import_path,
            "-d",
            self.dataset,
            "-m",
            self.model,
            "-e",
            "docker",
            "-n",
            "1",
            "--n-attempts",
            "1",
            "--agent-setup-timeout-multiplier",
            f"{self.agent_setup_timeout_multiplier:g}",
            "--ak",
            f"api_base={self.api_base}",
        ]
        if not self.delete_environment:
            command.append("--no-delete")
        agent_kwargs = redact_agent_kwargs(self.agent_kwargs) if redact else self.agent_kwargs
        for key, value in agent_kwargs.items():
            command.extend(["--ak", f"{key}={value}"])
        command.extend(["-i", task_id, "--job-name", JOB_NAME, "--jobs-dir", str(jobs_dir)])
        return command

    def environment(
        self, *, project_dir: Path, attempt_dir: Path, candidate_import_path: str
    ) -> tuple[dict[str, str], str]:
        """Harbor's environment and the agent import path it loads (the Azure token wrapper when it is used)."""
        environment = scrubbed_environment()
        python_paths = [str(project_dir)]
        if environment.get("PYTHONPATH"):
            python_paths.append(environment["PYTHONPATH"])
        environment["TBENCH_CANDIDATE_IMPORT_PATH"] = candidate_import_path
        if self.auth_mode != "azure_cli_helper":
            environment["PYTHONPATH"] = os.pathsep.join(python_paths)
            environment["OPENAI_API_KEY"] = self.api_key
            environment["OPENAI_API_BASE"] = self.api_base
            return environment, candidate_import_path

        snapshot = attempt_dir / SNAPSHOT_PACKAGE
        snapshot.mkdir(parents=True, exist_ok=True)
        for name in WRAPPER_FILES:
            shutil.copy2(_WRAPPER_SOURCE / name, snapshot / name)
        assert self.azure_config_dir is not None and self.azure_resource is not None
        environment["PYTHONPATH"] = os.pathsep.join([str(attempt_dir), *python_paths])
        environment.update(
            {
                "AZURE_API_BASE": self.api_base,
                "AZURE_API_VERSION": self.api_version,
                "TB2_AGENT_MODEL": self.model.removeprefix("azure/"),
                "TB2_AGENT_MODEL_PROVIDER": "azure",
                "TB2_AGENT_MODEL_ENDPOINT": self.api_base,
                "TB2_AGENT_AZURE_CONFIG_DIR": str(self.azure_config_dir),
                "TB2_AGENT_AZURE_RESOURCE": self.azure_resource,
                "TBENCH_AGENT_AZURE_CONFIG_DIR": str(self.azure_config_dir),
                "TBENCH_AGENT_AZURE_RESOURCE": self.azure_resource,
                "TBENCH_AGENT_TOKEN_HELPER_TTL_MS": str(self.token_helper_ttl_ms),
            }
        )
        reasoning_effort = self.agent_kwargs.get("reasoning_effort")
        if reasoning_effort:
            environment["TB2_AGENT_REASONING_EFFORT"] = reasoning_effort
        return environment, _WRAPPER_IMPORT_PATH

    def run(self, request: HarborRunRequest) -> HarborRun:
        if request.attempt_dir.exists():
            # A previous process stopped during this attempt; its output is incomplete.
            shutil.rmtree(request.attempt_dir)
        request.attempt_dir.mkdir(parents=True)
        environment, import_path = self.environment(
            project_dir=request.project_dir,
            attempt_dir=request.attempt_dir,
            candidate_import_path=request.agent_import_path,
        )
        command = self.command(task_id=request.task_id, jobs_dir=request.attempt_dir, agent_import_path=import_path)
        logged_command = self.command(
            task_id=request.task_id, jobs_dir=request.attempt_dir, agent_import_path=import_path, redact=True
        )
        log_path = request.attempt_dir / "harbor.log"
        timed_out = False
        with log_path.open("w", encoding="utf-8") as log:
            log.write("$ " + " ".join(logged_command) + "\n")
            log.flush()
            process = subprocess.Popen(
                command,
                cwd=request.project_dir,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                return_code = process.wait(timeout=self.task_timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                log.write(f"\n[AUTOSADDLER] Harbor did not finish within {self.task_timeout_seconds}s\n")
                log.flush()
                _kill_group(process)
                return_code = -1
        job_dir = request.attempt_dir / JOB_NAME
        trial_dir = find_trial_dir(job_dir, request.task_id)
        # The trial's containers form a compose project named after the trial, whose name has a random suffix, so
        # they are found through the trial directory. Harbor creates that directory before it creates the environment,
        # so a job killed before the directory exists has no containers to remove.
        if timed_out and trial_dir is not None:
            remove_trial_containers(trial_dir.name)
        if return_code != 0:
            logger.warning("Harbor job for %s exited with %s; see %s", request.task_id, return_code, log_path)
        return HarborRun(
            task_id=request.task_id,
            job_dir=job_dir,
            trial_dir=trial_dir,
            log_path=log_path,
            return_code=return_code,
            timed_out=timed_out,
        )


def find_trial_dir(job_dir: Path, task_id: str) -> Path | None:
    if not job_dir.is_dir():
        return None
    trials = sorted(path for path in job_dir.iterdir() if path.is_dir() and path.name.rsplit("__", 1)[0] == task_id)
    if len(trials) > 1:
        raise RuntimeError(f"Harbor wrote {len(trials)} trials for {task_id}; one attempt per job is required")
    return trials[0] if trials else None


def read_trial_result(trial_dir: Path | None) -> dict[str, object] | None:
    """The trial's ``result.json``, or ``None`` when it is missing or not a JSON object."""
    if trial_dir is None:
        return None
    path = trial_dir / "result.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


@dataclass(frozen=True, slots=True)
class TrialOutcome:
    """Reward, binary score, token usage and exception of one Harbor trial (the pre-V3 adapter's fields)."""

    reward: float | None
    score: float
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_usd: float | None
    episodes: int
    exception_type: str
    exception_message: str


def trial_outcome(result: Mapping[str, object]) -> TrialOutcome:
    verifier = result.get("verifier_result")
    rewards = verifier.get("rewards") if isinstance(verifier, Mapping) else None
    raw_reward = rewards.get("reward") if isinstance(rewards, Mapping) else None
    reward = float(raw_reward) if _is_number(raw_reward) else None
    agent = result.get("agent_result")
    agent = agent if isinstance(agent, Mapping) else {}
    metadata = agent.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    exception = result.get("exception_info")
    exception = exception if isinstance(exception, Mapping) else {}
    cost = agent.get("cost_usd")
    return TrialOutcome(
        reward=reward,
        score=1.0 if reward is not None and reward > 0 else 0.0,
        input_tokens=_int(agent.get("n_input_tokens")),
        cached_input_tokens=_int(agent.get("n_cache_tokens")),
        output_tokens=_int(agent.get("n_output_tokens")),
        cost_usd=float(cost) if _is_number(cost) else None,  # type: ignore[arg-type]
        episodes=_int(metadata.get("n_episodes")),
        exception_type=str(exception.get("exception_type") or ""),
        exception_message=str(exception.get("exception_message") or "")[-2000:],
    )


def detect_infrastructure_failure(run: HarborRun, result: Mapping[str, object] | None) -> dict[str, str] | None:
    """Why this Harbor job is not a valid task outcome, or ``None`` when its trial can be scored.

    As in the pre-V3 adapter, a trial exception (agent or verifier timeout, a tmux error, a missing reward file) is
    an ordinary task failure; a job without a readable result is an infrastructure failure. A model-provider
    exception is also treated as infrastructure, so a provider outage is never scored as the agent's failure.
    """
    exception = result.get("exception_info") if result is not None else None
    host = _host_failure(run, result, exception)
    if host is not None:
        return _failure("host_environment_failure", f"{host}; see {run.log_path}")
    if run.timed_out:
        return _failure("harbor_timeout", f"Harbor did not finish; see {run.log_path}")
    if result is None:
        present = run.trial_dir is not None and (run.trial_dir / "result.json").exists()
        reason = "invalid_result" if present else "missing_result"
        return _failure(reason, f"Harbor exited with {run.return_code}; see {run.log_path}")
    if run.return_code != 0:
        return _failure("harbor_exit", f"Harbor exited with {run.return_code}; see {run.log_path}")
    task_name = result.get("task_name")
    if task_name not in (None, run.task_id):
        return _failure("wrong_task", f"Harbor ran {task_name!r} instead of {run.task_id!r}")
    exception_type = exception.get("exception_type") if isinstance(exception, Mapping) else None
    if exception_type in PROVIDER_EXCEPTIONS:
        message = str(exception.get("exception_message") or "") if isinstance(exception, Mapping) else ""
        return _failure("provider_error", f"{exception_type}: {message[-500:]}")
    return None


@dataclass(frozen=True, slots=True)
class TrajectorySummary:
    instruction: str
    episodes: int


def trajectory_summary(trial_dir: Path | None) -> TrajectorySummary:
    """The task instruction and the agent's episode count, recovered from Harbor's agent logs."""
    if trial_dir is None:
        return TrajectorySummary(instruction="", episodes=0)
    episodes = sorted(
        (path for path in (trial_dir / "agent").glob("episode-*") if path.is_dir()),
        key=lambda path: _int(path.name.rpartition("-")[2]),
    )
    instruction = ""
    if episodes:
        prompt = _read_text(episodes[0] / "prompt.txt", limit=200_000)
        marker = "Task Description:\n"
        if marker in prompt:
            instruction = prompt.split(marker, 1)[1].split("\nCurrent terminal state:", 1)[0].strip()
    return TrajectorySummary(instruction=instruction[:20_000], episodes=len(episodes))


def read_tail(path: Path, *, limit: int) -> str:
    return _read_text(path, limit=limit, tail_only=True)


def remove_trial_containers(trial_name: str) -> None:
    """Remove the containers of one killed trial (Harbor names its compose project after the trial)."""
    project = trial_name.lower()
    if not re.match(r"^[a-z0-9]", project):
        project = "0" + project
    project = re.sub(r"[^a-z0-9_-]", "-", project)
    try:
        ids = subprocess.run(
            ["docker", "ps", "-aq", "--filter", f"label=com.docker.compose.project={project}"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        ).stdout.split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], capture_output=True, timeout=120, check=False)
    except Exception:
        logger.exception("Failed to remove containers of Harbor trial %s", trial_name)


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def _read_text(path: Path, *, limit: int, tail_only: bool = False) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) <= limit:
        return text
    if tail_only:
        return "... [truncated] ...\n" + text[-limit:]
    half = limit // 2
    return text[:half] + "\n... [truncated] ...\n" + text[-half:]


def _host_failure(run: HarborRun, result: Mapping[str, object] | None, exception: object) -> str | None:
    """An unreachable Docker daemon or a full host disk behind a Harbor job that did not finish cleanly.

    A clean trial is never a host failure. ``harbor.log`` is Harbor's console output: its job and trial loggers, which
    also carry the candidate agent's own log records and warnings that quote task-container output, and tracebacks of
    the Harbor process. Trial exceptions go to the trial's ``result.json``, not to this log. A full disk is therefore
    a host failure only when Harbor itself failed (no readable result, or a non-zero exit): when Harbor recorded the
    trial and exited cleanly, a disk-full message in its log or in the trial's exception can come from the task
    container, which may be the agent's doing. An unreachable Docker daemon is a host failure either way.
    """
    if result is not None and run.return_code == 0 and exception is None:
        return None
    log = _read_text(run.log_path, limit=1_000_000, tail_only=True)
    found = _DOCKER_UNAVAILABLE.search(log)
    if found is None and (result is None or run.return_code != 0):
        found = _DISK_FULL.search(log)
    if found is not None:
        return found.group(0)
    message = str(exception.get("exception_message") or "") if isinstance(exception, Mapping) else ""
    found = _DOCKER_UNAVAILABLE.search(message)
    return found.group(0) if found is not None else None


def _failure(reason: str, detail: str) -> dict[str, str]:
    return {"reason": reason, "detail": detail}


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return 0
