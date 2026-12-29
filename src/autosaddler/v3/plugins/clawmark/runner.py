"""Run one ClawMark task against a built OpenClaw candidate.

Ported from ``autosaddler-exp`` (``OpenClawAdapter._run_clawmark_task`` and its infrastructure-failure checks).
ClawMark spins up its own Docker compose group per task (``main`` with OpenClaw, ``radicale``, ``greenmail``) and
writes ``<results-dir>/<model>/<task>/result.json`` and ``messages.jsonl``. Tasks, checkers and credentials come
from the fixed ClawMark checkout; only the OpenClaw build and its config come from the candidate.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import signal
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_RATE_LIMIT_MARKERS = ("429", "RateLimitError", "rate limit", "retry-after", "too many requests")
_PROVIDER_CONTEXT = re.compile(r"(?i)\b(azure|openai|gpt-|provider|upstream|response_status)\b")
_TRANSPORT_FAILURE = re.compile(
    r"(?i)(ECONNREFUSED|RemoteProtocolError|ConnectError|connection attempts failed|"
    r"server disconnected|incomplete chunked read|peer closed connection|"
    r"upstream connect error or disconnect/reset before headers|"
    r"reset reason: connection termination|LLM request timed out)"
)
TIMEOUT_MARKER = "[AUTOSADDLER] scenario_timeout scored as task failure"
INFRA_TIMEOUT_MARKER = "[AUTOSADDLER_INFRA] scenario_timeout"
# Failures of the host or of the benchmark environment itself: they would fail every task alike, so an evaluation
# that still has them after its retries stops the run instead of recording results.
FATAL_INFRASTRUCTURE_REASONS = frozenset({"benchmark_setup_failure", "host_environment_failure"})
_HOST_FAILURE = re.compile(r"(?i)(Cannot connect to the Docker daemon|No space left on device)")


@dataclass(frozen=True, slots=True)
class TaskRunRequest:
    task_id: str
    task_dir: Path
    results_dir: Path
    compose_file: Path
    openclaw_config: Path | None
    environment: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class TaskRun:
    """Where one ClawMark run left its output. ``result_dir`` is ``None`` when no result was written."""

    task_id: str
    results_dir: Path
    result_dir: Path | None
    log_path: Path
    timed_out: bool
    return_code: int


class ClawMarkRunner:
    def __init__(
        self,
        *,
        clawmark_repo: Path,
        clawmark_command: str,
        model_inputs: Sequence[str],
        max_stages: int | None,
        scenario_timeout_seconds: int,
        timeout_is_task_failure: bool,
    ) -> None:
        self.clawmark_repo = clawmark_repo
        self.clawmark_command = clawmark_command
        self.model_inputs = tuple(model_inputs)
        self.max_stages = max_stages
        self.scenario_timeout_seconds = scenario_timeout_seconds
        self.timeout_is_task_failure = timeout_is_task_failure

    def run(self, request: TaskRunRequest) -> TaskRun:
        parts = [
            self.clawmark_command,
            f"--task {shlex.quote(str(request.task_dir))}",
            f"--results-dir {shlex.quote(str(request.results_dir))}",
            f"--compose-file {shlex.quote(str(request.compose_file))}",
        ]
        if request.openclaw_config is not None and request.openclaw_config.is_file():
            parts.append(f"--openclaw-config {shlex.quote(str(request.openclaw_config))}")
        if self.model_inputs:
            parts.append("--model-inputs " + " ".join(shlex.quote(item) for item in self.model_inputs))
        if self.max_stages is not None:
            parts.append(f"--max-stages {self.max_stages}")
        command = " ".join(parts)
        activate = self.clawmark_repo / ".venv/bin/activate"
        prefix = f"cd {shlex.quote(str(self.clawmark_repo))}"
        if activate.is_file():
            prefix += " && source .venv/bin/activate"
        shell_command = f"{prefix} && {command}"

        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", request.task_id)
        request.results_dir.mkdir(parents=True, exist_ok=True)
        log_path = request.results_dir.parent / f"clawmark_{safe_id}.log"
        timed_out = False
        with log_path.open("w", encoding="utf-8") as log:
            log.write(f"$ {command}\n")
            log.flush()
            process = subprocess.Popen(
                shell_command,
                shell=True,
                executable="/bin/bash",
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, **request.environment},
                start_new_session=True,
            )
            try:
                return_code = process.wait(timeout=self.scenario_timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                log.write("\n" + (TIMEOUT_MARKER if self.timeout_is_task_failure else INFRA_TIMEOUT_MARKER) + "\n")
                log.flush()
                _kill_group(process)
                _remove_task_containers(safe_id, request.compose_file)
                return_code = -1
        if return_code != 0:
            logger.warning("ClawMark task %s exited with %s; see %s", request.task_id, return_code, log_path)
        result_dir = find_task_result_dir(request.results_dir, request.task_id)
        if timed_out and self.timeout_is_task_failure:
            result_dir = write_timeout_failure_result(
                request.results_dir,
                request.task_id,
                timeout_seconds=self.scenario_timeout_seconds,
                result_dir=result_dir,
            )
        return TaskRun(
            task_id=request.task_id,
            results_dir=request.results_dir,
            result_dir=result_dir,
            log_path=log_path,
            timed_out=timed_out,
            return_code=return_code,
        )


def find_task_result_dir(results_dir: Path, task_id: str) -> Path | None:
    """ClawMark writes ``<results_dir>/<model_slug>/<task_id>/``."""
    if not results_dir.is_dir():
        return None
    for model_dir in sorted(path for path in results_dir.iterdir() if path.is_dir()):
        if (model_dir / task_id).is_dir():
            return model_dir / task_id
    return None


def write_timeout_failure_result(
    results_dir: Path,
    task_id: str,
    *,
    timeout_seconds: int,
    result_dir: Path | None,
) -> Path:
    """Record a scenario timeout as an ordinary task failure (score 0), keeping any partial checker output."""
    target = result_dir if result_dir is not None else results_dir / "timeout" / task_id
    target.mkdir(parents=True, exist_ok=True)
    path = target / "result.json"
    data: dict[str, object] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            data = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            data = {}
    data.update(
        {
            "task_id": task_id,
            "score": 0.0,
            "status": "failed",
            "has_exception": True,
            "execution_time": float(timeout_seconds),
            "timeout": {"scenario_timeout_s": timeout_seconds, "scored_as": "task_failure"},
        }
    )
    data.setdefault("stages", [])
    data.setdefault("rubric", [])
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return target


def detect_infrastructure_failure(
    run: TaskRun,
    trace_path: Path | None,
    *,
    model_calls: int | None = None,
) -> dict[str, str] | None:
    """A retryable infrastructure failure, or ``None``.

    External API or tool errors during the agent's work are ordinary task behaviour. Benchmark setup failures and
    model-provider failures (rate limits, 5xx, broken connections) are infrastructure and must be retried rather
    than scored. ``model_calls`` is the number of agent model calls the capture proxy saw (``None`` when unknown):
    a stage that failed with an error before the agent made any call failed in the benchmark's own setup (for
    example expired Google or Notion credentials), not because of the candidate.
    """
    log_text = _read_text(run.log_path)
    host = _HOST_FAILURE.search(log_text)
    if host is not None:
        return _failure("host_environment_failure", host.group(0), "task_log")
    if (
        "ERROR clawmark.main: Task" in log_text
        and "failed: Notion API error 409" in log_text
        and '"code":"conflict_error"' in log_text
    ):
        return _failure("benchmark_state_conflict", "Notion API error 409: conflict_error", "task_log")
    if INFRA_TIMEOUT_MARKER in log_text:
        return _failure("scenario_timeout", INFRA_TIMEOUT_MARKER, "task_log")
    result_path = run.result_dir / "result.json" if run.result_dir is not None else None
    found = _benchmark_setup_rate_limit(result_path)
    if found is not None:
        return _failure("benchmark_setup_rate_limit", found, "result")
    if model_calls == 0:
        setup_error = _stage_error(result_path)
        if setup_error is not None:
            return _failure("benchmark_setup_failure", setup_error, "result")
    checks: list[tuple[str, Path | None]] = [
        ("proxy_trace", trace_path),
        ("proxy_bodies", trace_path.with_name(f"{trace_path.stem}_bodies.jsonl") if trace_path is not None else None),
        ("messages", run.result_dir / "messages.jsonl" if run.result_dir is not None else None),
        ("result", result_path),
    ]
    for source, path in checks:
        if path is None or not path.is_file():
            continue
        lines = _read_text(path).splitlines()
        rate_limit = _first(lines, _message_rate_limit) if source == "messages" else _first(lines, _provider_rate_limit)
        if rate_limit is not None:
            return _failure("provider_rate_limit", rate_limit, source)
        transport = _first(lines, _transport_failure)
        if transport is not None:
            return _failure("provider_transport_failure", transport, source)
    return None


def trace_usage(trace_path: Path | None) -> list[dict[str, int]]:
    """Per-call token usage from a capture-proxy trace."""
    if trace_path is None or not trace_path.is_file():
        return []
    rows = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or not any(
            key in row for key in ("prompt_tokens", "cache_read_tokens", "completion_tokens")
        ):
            continue
        rows.append(
            {
                "input_tokens": int(row.get("prompt_tokens") or 0),
                "cached_input_tokens": int(row.get("cache_read_tokens") or 0),
                "output_tokens": int(row.get("completion_tokens") or 0),
            }
        )
    return rows


def _failure(reason: str, detail: str, source: str) -> dict[str, str]:
    return {"reason": reason, "source": source, "detail": f"{source}: {detail[:700]}"}


def _read_text(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _first(lines: Sequence[str], check) -> str | None:
    for line in lines:
        found = check(line)
        if found is not None:
            return found
    return None


def _rate_limit_marker(text: str) -> str | None:
    lowered = text.lower()
    for marker in _RATE_LIMIT_MARKERS:
        if marker == "429":
            if (
                re.search(r"(?i)\b(status|status_code|code|http)\b[^\n]{0,40}\b429\b", text)
                or re.search(r"(?i)\b429\b[^\n]{0,80}\b(too many|rate|retry|limit|error)\b", text)
                or re.search(r"(?i)\b(too many|rate|retry|limit|error)\b[^\n]{0,80}\b429\b", text)
            ):
                return marker
        elif marker.lower() in lowered:
            return marker
    return None


def _provider_rate_limit(line: str) -> str | None:
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        marker = _rate_limit_marker(line)
        return line.strip() if marker is not None and _PROVIDER_CONTEXT.search(line) else None
    if not isinstance(row, dict):
        return None
    response = row.get("response")
    statuses = [row.get("status"), row.get("status_code"), row.get("response_status")]
    if isinstance(response, dict):
        statuses.extend((response.get("status"), response.get("status_code")))
    if 429 in statuses:
        return line.strip()
    for key in ("error", "exception", "provider_error", "upstream_error"):
        value = row.get(key)
        if not value:
            continue
        text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
        if _rate_limit_marker(text) is not None and _PROVIDER_CONTEXT.search(text):
            return text
    return None


def _message_rate_limit(line: str) -> str | None:
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    message = row.get("message") if isinstance(row, dict) else None
    if not isinstance(message, dict):
        return None
    candidates = [message.get(key) for key in ("errorMessage", "error", "providerError", "upstreamError")]
    details = message.get("details")
    if isinstance(details, dict):
        candidates.extend(details.get(key) for key in ("errorMessage", "error", "providerError", "upstreamError"))
    for value in candidates:
        if not value:
            continue
        text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
        if _rate_limit_marker(text) is not None and _PROVIDER_CONTEXT.search(text):
            return text
    return None


def _transport_failure(line: str) -> str | None:
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        match = _TRANSPORT_FAILURE.search(line)
        return line.strip() if match is not None else None
    if not isinstance(row, dict):
        return None
    response = row.get("response")
    statuses = [row.get("status"), row.get("status_code"), row.get("response_status")]
    if isinstance(response, dict):
        statuses.extend((response.get("status"), response.get("status_code")))
    if any(isinstance(status, int) and not isinstance(status, bool) and 500 <= status <= 599 for status in statuses):
        return line.strip()
    texts = [row.get("error")]
    if isinstance(response, dict):
        texts.append(response.get("error"))
    message = row.get("message")
    if isinstance(message, dict):
        texts.append(message.get("errorMessage"))
    stages = row.get("stages")
    if isinstance(stages, list):
        texts.extend(stage.get("error") for stage in stages if isinstance(stage, dict))
    for text in texts:
        if isinstance(text, str) and _TRANSPORT_FAILURE.search(text):
            return text
    return None


def _benchmark_setup_rate_limit(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, json.JSONDecodeError):
        return None
    stages = result.get("stages") if isinstance(result, dict) else None
    if not isinstance(stages, list):
        return None
    for stage in stages:
        if not isinstance(stage, dict) or stage.get("success") is not False:
            continue
        error = stage.get("error")
        if not isinstance(error, str) or not re.search(r"(?i)\b(?:http(?:error)?\s*)?429\b", error):
            continue
        if re.search(r"(?i)RATE_LIMIT_EXCEEDED|RESOURCE_EXHAUSTED|Quota exceeded|Too Many Requests", error):
            return error
    return None


def _stage_error(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, json.JSONDecodeError):
        return None
    stages = result.get("stages") if isinstance(result, dict) else None
    if not isinstance(stages, list):
        return None
    for stage in stages:
        if isinstance(stage, dict) and stage.get("success") is False and isinstance(stage.get("error"), str):
            return stage["error"]
    return None


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def _remove_task_containers(safe_id: str, compose_file: Path) -> None:
    """Remove this task's lingering containers (only those started from this run's compose file)."""
    try:
        rows = subprocess.run(
            [
                "docker",
                "ps",
                "-a",
                "--filter",
                f"name=clawmark-{safe_id}-",
                "--format",
                '{{.ID}}\t{{.Label "com.docker.compose.project.config_files"}}',
            ],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        owned = [
            row.partition("\t")[0].strip()
            for row in rows.splitlines()
            if row.strip() and str(compose_file) in row.partition("\t")[2]
        ]
        if owned:
            subprocess.run(["docker", "rm", "-f", *owned], capture_output=True, timeout=120, check=False)
    except Exception:
        logger.exception("Failed to remove containers for ClawMark task %s", safe_id)
