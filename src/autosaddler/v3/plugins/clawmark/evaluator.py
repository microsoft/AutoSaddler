"""Evaluate an OpenClaw candidate on ClawMark tasks.

For each requested task and repetition: build the candidate (cached), run ClawMark through a dedicated worker
proxy, retry infrastructure failures with backoff, and record one observation. As in the pre-V2 adapter, the score
is ClawMark's weighted rubric pass rate in ``[0, 1]`` and a run passes only at ``1.0``; a scenario timeout is an
ordinary task failure with score 0. A task whose infrastructure keeps failing is recorded as an execution error, so
it never contributes a zero score to the optimization signal; a host failure (Docker unreachable, disk full) or a
benchmark setup failure stops the run instead. Also as in the adapter, a run that ends without a ``result.json`` and
without any infrastructure marker is recorded with status ``missing`` as a task failure with score 0.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from autosaddler.v3.core.domain import (
    ArtifactRef,
    Candidate,
    Case,
    Cost,
    Evaluation,
    JsonValue,
    Observation,
    canonical_json,
    sha256_digest,
)
from autosaddler.v3.core.ports import EvaluationContext, HarnessSpace
from autosaddler.v3.plugins.clawmark.build import OpenClawSourceBuilder, write_compose_with_mounts
from autosaddler.v3.plugins.clawmark.routing import ClawOptRouter
from autosaddler.v3.plugins.clawmark.runner import (
    FATAL_INFRASTRUCTURE_REASONS,
    ClawMarkRunner,
    TaskRun,
    TaskRunRequest,
    detect_infrastructure_failure,
    trace_usage,
)
from autosaddler.v3.prompting.models import Usage

logger = logging.getLogger(__name__)

TRACE_SCHEMA_VERSION = "autosaddler-clawmark-observation/v1"


@dataclass(frozen=True, slots=True)
class _AttemptResult:
    run: TaskRun
    trace_path: Path | None
    failure: dict[str, str] | None


class _EvaluationStopped(Exception):
    """Another key of the same evaluation failed, so this key starts no further attempt."""


async def _backoff(seconds: float, stop: asyncio.Event | None) -> None:
    if stop is None:
        await asyncio.sleep(seconds)
        return
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
    except TimeoutError:
        pass


class ClawMarkEvaluator:
    def __init__(
        self,
        *,
        harness_space: HarnessSpace,
        runner: ClawMarkRunner,
        builder: OpenClawSourceBuilder,
        base_compose: Path,
        clawmark_repo: Path,
        openclaw_config_path: PurePosixPath,
        model: str,
        api_format: str,
        router: ClawOptRouter | None,
        train_max_concurrent: int,
        development_max_concurrent: int,
        infrastructure_retries: int,
        rate_limit_backoff_seconds: float,
        rate_limit_backoff_jitter_seconds: float,
        evaluator_fingerprint: str,
        artifact_root: Path,
    ) -> None:
        if router is not None and router.workers < max(train_max_concurrent, development_max_concurrent):
            raise ValueError("ClawMark router needs one proxy per concurrent task")
        self.harness_space = harness_space
        self.runner = runner
        self.builder = builder
        self.base_compose = base_compose
        self.clawmark_repo = clawmark_repo
        self.openclaw_config_path = openclaw_config_path
        self.model = model
        self.api_format = api_format
        self.router = router
        self.train_max_concurrent = train_max_concurrent
        self.development_max_concurrent = development_max_concurrent
        self.infrastructure_retries = infrastructure_retries
        self.rate_limit_backoff_seconds = rate_limit_backoff_seconds
        self.rate_limit_backoff_jitter_seconds = rate_limit_backoff_jitter_seconds
        self.fingerprint = evaluator_fingerprint
        self.artifact_root = artifact_root.resolve()

    async def evaluate(self, candidate: Candidate, cases: Sequence[Case], context: EvaluationContext) -> Evaluation:
        if not cases or any(case.split != context.split for case in cases):
            raise ValueError("ClawMark evaluator cases must match EvaluationContext.split")
        keys = [(case, repetition) for case in cases for repetition in range(context.repetitions)]
        latest: dict[tuple[str, int], Observation] = {}
        for case, repetition in keys:
            completed = context.attempt_sink.completed(
                candidate_id=candidate.candidate_id,
                case_id=case.case_id,
                repetition=repetition,
            )
            if completed is not None:
                latest[(case.case_id, repetition)] = completed
        pending = [(case, repetition) for case, repetition in keys if (case.case_id, repetition) not in latest]

        if pending:
            if self.router is not None:
                await asyncio.to_thread(self.router.start)
            materialized = self.harness_space.materialize(candidate, "evaluate")
            try:
                built = await asyncio.to_thread(
                    self.builder.ensure_built,
                    materialized.root,
                    log_path=context.artifact_dir / "build.log",
                )
                compose_file = write_compose_with_mounts(
                    self.base_compose,
                    self.builder.compose_mounts(built, materialized.root),
                    context.artifact_dir / "compose.source.yaml",
                )
                openclaw_config = materialized.root / self.openclaw_config_path
                concurrency = self.train_max_concurrent if context.split == "train" else self.development_max_concurrent
                workers: asyncio.Queue[int] = asyncio.Queue()
                for worker in range(concurrency):
                    workers.put_nowait(worker)

                # After one key fails, no key starts a new attempt, but every attempt already running finishes and
                # is recorded before the worktree is released: its thread may still be reading the worktree.
                stop = asyncio.Event()
                errors: list[Exception] = []

                async def run_key(case: Case, repetition: int) -> None:
                    worker = await workers.get()
                    try:
                        if stop.is_set():
                            return
                        latest[(case.case_id, repetition)] = await self._run_with_retries(
                            candidate=candidate,
                            case=case,
                            repetition=repetition,
                            context=context,
                            compose_file=compose_file,
                            openclaw_config=openclaw_config,
                            worker=worker,
                            stop=stop,
                        )
                    except _EvaluationStopped:
                        pass
                    except Exception as error:
                        errors.append(error)
                        stop.set()
                    finally:
                        workers.put_nowait(worker)

                await asyncio.gather(*(run_key(case, repetition) for case, repetition in pending))
                if errors:
                    raise errors[0]
            finally:
                materialized.release()

        observations = sorted(latest.values(), key=lambda item: (item.case_id, item.repetition))
        return Evaluation(
            evaluation_id=sha256_digest(context.operation_id),
            candidate_id=candidate.candidate_id,
            split=context.split,
            purpose=context.purpose,
            iteration=context.iteration,
            requested_case_ids=tuple(case.case_id for case in cases),
            observations=tuple(observations),
            artifact_dir=ArtifactRef(
                uri=context.artifact_dir.relative_to(self.artifact_root).as_posix(),
                kind="clawmark-evaluation-directory",
            ),
        )

    async def _run_with_retries(
        self,
        *,
        candidate: Candidate,
        case: Case,
        repetition: int,
        context: EvaluationContext,
        compose_file: Path,
        openclaw_config: Path,
        worker: int,
        stop: asyncio.Event | None = None,
    ) -> Observation:
        maximum_attempts = self.infrastructure_retries + 1
        key_dir = context.artifact_dir / "tasks" / f"{case.case_id}-{repetition}"
        # Failures recorded before a resume count against the same budget.
        failures = _recorded_failures(key_dir)
        while True:
            if stop is not None and stop.is_set():
                raise _EvaluationStopped
            attempt_id, attempt_number = context.attempt_sink.start(
                candidate_id=candidate.candidate_id,
                case_id=case.case_id,
                repetition=repetition,
            )
            attempt_dir = key_dir / f"attempt-{attempt_number:03d}"
            result = await asyncio.to_thread(
                self._attempt,
                case=case,
                attempt_dir=attempt_dir,
                compose_file=compose_file,
                openclaw_config=openclaw_config,
                worker=worker,
            )
            usage_rows = trace_usage(result.trace_path)
            for row in usage_rows:
                context.attempt_sink.observe_usage(
                    attempt_id,
                    Usage(
                        input_tokens=row["input_tokens"],
                        cached_input_tokens=row["cached_input_tokens"],
                        output_tokens=row["output_tokens"],
                        model=self.model,
                        role="task_agent",
                    ),
                )
            cost = Cost(
                rollouts=1,
                input_tokens=sum(row["input_tokens"] for row in usage_rows),
                output_tokens=sum(row["output_tokens"] for row in usage_rows),
            )
            if result.failure is not None:
                (attempt_dir / "infrastructure-error.json").write_text(
                    canonical_json(result.failure) + "\n", encoding="utf-8"
                )
                failures += 1
                if failures < maximum_attempts:
                    context.attempt_sink.fail(attempt_id, result.failure["reason"], cost)
                    await _backoff(self._backoff_seconds(result.failure, failures - 1), stop)
                    continue
                if result.failure["reason"] in FATAL_INFRASTRUCTURE_REASONS:
                    context.attempt_sink.fail(attempt_id, result.failure["reason"], cost)
                    raise RuntimeError(
                        f"ClawMark benchmark environment failed for {case.case_id} after {failures} attempts; "
                        f"fix it and resume the run: {result.failure['detail']}"
                    )
            observation = self._observation(
                candidate=candidate,
                case=case,
                repetition=repetition,
                attempt_number=attempt_number,
                result=result,
                attempt_dir=attempt_dir,
                usage_rows=usage_rows,
            )
            context.attempt_sink.complete(attempt_id, observation, cost)
            return observation

    def _attempt(
        self,
        *,
        case: Case,
        attempt_dir: Path,
        compose_file: Path,
        openclaw_config: Path,
        worker: int,
    ) -> _AttemptResult:
        environment = {"MODEL": self.model, "API_FORMAT": self.api_format, "CLAWMARK_REPO": str(self.clawmark_repo)}
        if self.router is not None:
            self.router.ensure_worker_ready(worker)
            self.router.discard_trace(worker)
            environment.update(self.router.runner_environment(worker))
        if attempt_dir.exists():
            # A previous process stopped during this attempt; its output is incomplete.
            shutil.rmtree(attempt_dir)
        attempt_dir.mkdir(parents=True, exist_ok=True)
        task_path = case.payload.get("task_path")
        if not isinstance(task_path, str):
            raise TypeError(f"ClawMark case {case.case_id} has no task_path")
        run = self.runner.run(
            TaskRunRequest(
                task_id=case.case_id,
                task_dir=self.clawmark_repo / task_path,
                results_dir=attempt_dir / "run",
                compose_file=compose_file,
                openclaw_config=openclaw_config,
                environment=environment,
            )
        )
        trace_path = (
            self.router.snapshot_trace(worker, attempt_dir / "proxy_trace.jsonl") if self.router is not None else None
        )
        model_calls = len(trace_usage(trace_path)) if self.router is not None else None
        return _AttemptResult(
            run=run,
            trace_path=trace_path,
            failure=detect_infrastructure_failure(run, trace_path, model_calls=model_calls),
        )

    def _backoff_seconds(self, failure: dict[str, str], retry_index: int) -> float:
        base = self.rate_limit_backoff_seconds
        if failure.get("reason") != "provider_rate_limit":
            base = max(base, 1.0)
        return base * (2**retry_index) + self.rate_limit_backoff_jitter_seconds * random.random()

    def _observation(
        self,
        *,
        candidate: Candidate,
        case: Case,
        repetition: int,
        attempt_number: int,
        result: _AttemptResult,
        attempt_dir: Path,
        usage_rows: Sequence[dict[str, int]],
    ) -> Observation:
        run = result.run
        result_path = run.result_dir / "result.json" if run.result_dir is not None else None
        data: dict[str, object] = {}
        if result_path is not None and result_path.is_file():
            try:
                loaded = json.loads(result_path.read_text(encoding="utf-8"))
                data = loaded if isinstance(loaded, dict) else {}
            except (OSError, ValueError):
                data = {}
        if result.failure is not None:
            disposition = "execution_error"
            score: float | None = None
            status = "infra_invalid"
        else:
            raw_score = data.get("score")
            score = float(raw_score) if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool) else 0.0
            if not data:
                status = "missing"
            elif run.timed_out:
                status = "timeout"
            else:
                status = "passed" if score >= 1.0 else "failed"
            disposition = "success" if status == "passed" else "task_failure"

        messages = run.result_dir / "messages.jsonl" if run.result_dir is not None else None
        bodies = result.trace_path.with_name(f"{result.trace_path.stem}_bodies.jsonl") if result.trace_path else None
        trace_record: dict[str, JsonValue] = {
            "schema_version": TRACE_SCHEMA_VERSION,
            "task_id": case.case_id,
            "task_path": case.payload.get("task_path"),
            "status": status,
            "score": score,
            "timed_out": run.timed_out,
            "return_code": run.return_code,
            "execution_time": _json_number(data.get("execution_time")),
            "infrastructure_failure": dict(result.failure) if result.failure is not None else None,
            "rubric": _json(data.get("rubric", [])),
            "stages": _stage_summaries(data.get("stages")),
            "files": {
                "result": _relative(result_path, self.artifact_root),
                "messages": _relative(messages, self.artifact_root),
                "task_log": _relative(run.log_path, self.artifact_root),
                "proxy_trace": _relative(result.trace_path, self.artifact_root),
                "proxy_bodies": _relative(bodies, self.artifact_root),
                "task_workspace": _relative(
                    run.result_dir / "workspace" if run.result_dir is not None else None, self.artifact_root
                ),
            },
            "usage": {
                "calls": len(usage_rows),
                "input_tokens": sum(row["input_tokens"] for row in usage_rows),
                "cached_input_tokens": sum(row["cached_input_tokens"] for row in usage_rows),
                "output_tokens": sum(row["output_tokens"] for row in usage_rows),
            },
        }
        trace_path = attempt_dir / "observation.json"
        trace_path.write_text(canonical_json(trace_record) + "\n", encoding="utf-8")
        return Observation.create(
            candidate_id=candidate.candidate_id,
            case_id=case.case_id,
            split=case.split,
            repetition=repetition,
            disposition=disposition,  # type: ignore[arg-type]
            score=score,
            evaluator_fingerprint=self.fingerprint,
            output=_artifact(result_path, self.artifact_root, "clawmark-result")
            if result_path is not None and result_path.is_file()
            else None,
            trace=_artifact(trace_path, self.artifact_root, "clawmark-observation"),
            attempts=attempt_number,
            cost=Cost(rollouts=1),
            metadata={
                "status": status,
                "timed_out": run.timed_out,
                "infrastructure_failure": result.failure.get("reason") if result.failure is not None else None,
                "task_agent_calls": len(usage_rows),
            },
        )


def _artifact(path: Path, root: Path, kind: str) -> ArtifactRef:
    payload = path.read_bytes()
    return ArtifactRef(
        uri=path.relative_to(root).as_posix(), kind=kind, sha256=sha256_digest(payload), bytes=len(payload)
    )


def _recorded_failures(key_dir: Path) -> int:
    """Infrastructure failures already recorded for one task and repetition, including those of earlier processes."""
    return sum(1 for _ in key_dir.glob("attempt-*/infrastructure-error.json"))


def _relative(path: Path | None, root: Path) -> str | None:
    if path is None or not path.exists():
        return None
    resolved = path.resolve()
    return resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else str(resolved)


def _json(value: object) -> JsonValue:
    return json.loads(json.dumps(value, default=str))


def _json_number(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _stage_summaries(value: object) -> list[JsonValue]:
    """Per-stage checker outcomes (pass, weight, detail) without bulky payloads."""
    if not isinstance(value, list):
        return []
    summaries: list[JsonValue] = []
    for stage in value:
        if not isinstance(stage, dict):
            continue
        summaries.append(
            {
                key: _json(stage.get(key))
                for key in ("stage", "name", "success", "score", "error", "verification")
                if key in stage
            }
        )
    return summaries
