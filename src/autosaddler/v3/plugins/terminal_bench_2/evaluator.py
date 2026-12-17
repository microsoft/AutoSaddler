"""Evaluate a Terminus-2 harness candidate on Terminal-Bench 2.0 tasks.

For each requested task and repetition: run a single-trial Harbor job from the candidate's project directory, retry
infrastructure failures with backoff, and record one observation. As in the pre-V3 adapter, the score is binary (the
verifier reward is greater than zero) and a trial exception is an ordinary task failure. A task whose
infrastructure keeps failing is recorded as an execution error, so it never contributes a zero score to the
optimization signal.
"""

from __future__ import annotations

import asyncio
import logging
import random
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
from autosaddler.v3.plugins.terminal_bench_2.config import agent_module_path
from autosaddler.v3.plugins.terminal_bench_2.harbor import (
    FATAL_INFRASTRUCTURE_REASONS,
    HarborRun,
    HarborRunner,
    HarborRunRequest,
    TrialOutcome,
    detect_infrastructure_failure,
    read_tail,
    read_trial_result,
    trajectory_summary,
    trial_outcome,
)
from autosaddler.v3.prompting.models import Usage

logger = logging.getLogger(__name__)

TRACE_SCHEMA_VERSION = "autosaddler-terminal-bench-2-observation/v1"


@dataclass(frozen=True, slots=True)
class _AttemptResult:
    run: HarborRun
    outcome: TrialOutcome | None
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


class TerminalBench2Evaluator:
    def __init__(
        self,
        *,
        harness_space: HarnessSpace,
        runner: HarborRunner,
        project_subdir: PurePosixPath,
        agent_import_paths: Sequence[str],
        model: str,
        train_max_concurrent: int,
        development_max_concurrent: int,
        infrastructure_retries: int,
        rate_limit_backoff_seconds: float,
        rate_limit_backoff_jitter_seconds: float,
        evaluator_fingerprint: str,
        artifact_root: Path,
    ) -> None:
        if not agent_import_paths:
            raise ValueError("Terminal-Bench 2 evaluator needs at least one agent import path")
        self.harness_space = harness_space
        self.runner = runner
        self.project_subdir = project_subdir
        self.agent_import_paths = tuple(agent_import_paths)
        self.model = model
        self.train_max_concurrent = train_max_concurrent
        self.development_max_concurrent = development_max_concurrent
        self.infrastructure_retries = infrastructure_retries
        self.rate_limit_backoff_seconds = rate_limit_backoff_seconds
        self.rate_limit_backoff_jitter_seconds = rate_limit_backoff_jitter_seconds
        self.fingerprint = evaluator_fingerprint
        self.artifact_root = artifact_root.resolve()

    async def evaluate(self, candidate: Candidate, cases: Sequence[Case], context: EvaluationContext) -> Evaluation:
        if not cases or any(case.split != context.split for case in cases):
            raise ValueError("Terminal-Bench 2 evaluator cases must match EvaluationContext.split")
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
            materialized = self.harness_space.materialize(candidate, "evaluate")
            try:
                project_dir = materialized.root.joinpath(*self.project_subdir.parts)
                import_path = resolve_agent_import_path(project_dir, self.agent_import_paths)
                concurrency = self.train_max_concurrent if context.split == "train" else self.development_max_concurrent
                slots = asyncio.Semaphore(concurrency)

                # After one key fails, no key starts a new attempt, but every Harbor job already running finishes
                # and is recorded before the worktree is released: its thread may still be reading the worktree.
                stop = asyncio.Event()
                errors: list[Exception] = []

                async def run_key(case: Case, repetition: int) -> None:
                    async with slots:
                        if stop.is_set():
                            return
                        try:
                            latest[(case.case_id, repetition)] = await self._run_with_retries(
                                candidate=candidate,
                                case=case,
                                repetition=repetition,
                                context=context,
                                project_dir=project_dir,
                                import_path=import_path,
                                stop=stop,
                            )
                        except _EvaluationStopped:
                            pass
                        except Exception as error:
                            errors.append(error)
                            stop.set()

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
                kind="terminal-bench-2-evaluation-directory",
            ),
        )

    async def _run_with_retries(
        self,
        *,
        candidate: Candidate,
        case: Case,
        repetition: int,
        context: EvaluationContext,
        project_dir: Path,
        import_path: str,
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
            run = await asyncio.to_thread(
                self.runner.run,
                HarborRunRequest(
                    task_id=case.case_id,
                    attempt_dir=attempt_dir,
                    project_dir=project_dir,
                    agent_import_path=import_path,
                ),
            )
            result = read_trial_result(run.trial_dir)
            outcome = trial_outcome(result) if result is not None else None
            attempt = _AttemptResult(run=run, outcome=outcome, failure=detect_infrastructure_failure(run, result))
            if outcome is not None and (outcome.input_tokens or outcome.output_tokens):
                context.attempt_sink.observe_usage(
                    attempt_id,
                    Usage(
                        input_tokens=outcome.input_tokens,
                        cached_input_tokens=outcome.cached_input_tokens,
                        output_tokens=outcome.output_tokens,
                        model=self.model,
                        role="task_agent",
                    ),
                )
            cost = Cost(
                rollouts=1,
                input_tokens=outcome.input_tokens if outcome is not None else 0,
                output_tokens=outcome.output_tokens if outcome is not None else 0,
            )
            if attempt.failure is not None:
                (attempt_dir / "infrastructure-error.json").write_text(
                    canonical_json(attempt.failure) + "\n", encoding="utf-8"
                )
                failures += 1
                if failures < maximum_attempts:
                    context.attempt_sink.fail(attempt_id, attempt.failure["reason"], cost)
                    await _backoff(self._backoff_seconds(attempt.failure, failures - 1), stop)
                    continue
                if attempt.failure["reason"] in FATAL_INFRASTRUCTURE_REASONS:
                    context.attempt_sink.fail(attempt_id, attempt.failure["reason"], cost)
                    raise RuntimeError(
                        f"Terminal-Bench 2 host environment failed for {case.case_id} after {failures} attempts; "
                        f"fix it and resume the run: {attempt.failure['detail']}"
                    )
            observation = self._observation(
                candidate=candidate,
                case=case,
                repetition=repetition,
                attempt_number=attempt_number,
                attempt=attempt,
                attempt_dir=attempt_dir,
                import_path=import_path,
            )
            context.attempt_sink.complete(attempt_id, observation, cost)
            return observation

    def _backoff_seconds(self, failure: dict[str, str], retry_index: int) -> float:
        base = self.rate_limit_backoff_seconds
        if failure.get("reason") != "provider_error":
            base = max(base, 1.0)
        return base * (2**retry_index) + self.rate_limit_backoff_jitter_seconds * random.random()

    def _observation(
        self,
        *,
        candidate: Candidate,
        case: Case,
        repetition: int,
        attempt_number: int,
        attempt: _AttemptResult,
        attempt_dir: Path,
        import_path: str,
    ) -> Observation:
        run = attempt.run
        trial_dir = run.trial_dir
        outcome = attempt.outcome
        if attempt.failure is not None or outcome is None:
            disposition = "execution_error"
            score: float | None = None
            status = "infra_invalid"
        else:
            score = outcome.score
            status = "passed" if score >= 1.0 else "failed"
            disposition = "success" if status == "passed" else "task_failure"

        summary = trajectory_summary(trial_dir)
        verifier_output = read_tail(trial_dir / "verifier/test-stdout.txt", limit=4_000) if trial_dir else ""
        result_path = trial_dir / "result.json" if trial_dir is not None else None
        trace_record: dict[str, JsonValue] = {
            "schema_version": TRACE_SCHEMA_VERSION,
            "task_id": case.case_id,
            "category": case.payload.get("category"),
            "agent_import_path": import_path,
            "status": status,
            "score": score,
            "reward": outcome.reward if outcome is not None else None,
            "exception_type": (outcome.exception_type or None) if outcome is not None else None,
            "exception_message": (outcome.exception_message or None) if outcome is not None else None,
            "episodes": summary.episodes,
            "instruction": summary.instruction,
            "verifier_output_tail": verifier_output,
            "return_code": run.return_code,
            "harbor_timed_out": run.timed_out,
            "infrastructure_failure": dict(attempt.failure) if attempt.failure is not None else None,
            "files": {
                "result": _relative(result_path, self.artifact_root),
                "trial": _relative(trial_dir, self.artifact_root),
                "agent": _relative(trial_dir / "agent" if trial_dir else None, self.artifact_root),
                "trajectory": _relative(trial_dir / "agent/trajectory.json" if trial_dir else None, self.artifact_root),
                "terminal_pane": _relative(
                    trial_dir / "agent/terminus_2.pane" if trial_dir else None, self.artifact_root
                ),
                "verifier": _relative(trial_dir / "verifier" if trial_dir else None, self.artifact_root),
                "harbor_log": _relative(run.log_path, self.artifact_root),
            },
            "usage": {
                "input_tokens": outcome.input_tokens if outcome is not None else 0,
                "cached_input_tokens": outcome.cached_input_tokens if outcome is not None else 0,
                "output_tokens": outcome.output_tokens if outcome is not None else 0,
                "reported_cost_usd": outcome.cost_usd if outcome is not None else None,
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
            output=_artifact(result_path, self.artifact_root, "harbor-result")
            if result_path is not None and result_path.is_file()
            else None,
            trace=_artifact(trace_path, self.artifact_root, "terminal-bench-2-observation"),
            attempts=attempt_number,
            cost=Cost(rollouts=1),
            metadata={
                "status": status,
                "reward": outcome.reward if outcome is not None else None,
                "exception_type": (outcome.exception_type or None) if outcome is not None else None,
                "infrastructure_failure": attempt.failure.get("reason") if attempt.failure is not None else None,
                "episodes": summary.episodes,
            },
        )


def resolve_agent_import_path(project_dir: Path, import_paths: Sequence[str]) -> str:
    """The first configured agent whose module exists (a candidate may add ``agents/gepa_terminus2.py``)."""
    for import_path in import_paths:
        if project_dir.joinpath(*agent_module_path(import_path).parts).is_file():
            return import_path
    raise FileNotFoundError(f"No configured Terminal-Bench 2 agent module exists under {project_dir}")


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
