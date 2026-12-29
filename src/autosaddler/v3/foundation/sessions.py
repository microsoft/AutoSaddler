"""Session runner: runs coding-agent sessions with retries, resume, usage metering and budget records.

Adapted from the V2 engine's private session runtime so that any component can run a session, not only the
engine. Behaviour, operation IDs and event payloads are kept identical to V2.
"""

from __future__ import annotations

import asyncio
import math
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from autosaddler.v3.core.domain import ArtifactRef, JsonValue, canonical_json, sha256_digest
from autosaddler.v3.core.metrics import EventModelUsageSink
from autosaddler.v3.core.ports import (
    AgentProvider,
    HarnessSpace,
    MutationOutcome,
    MutationSession,
    WorkspaceDelta,
)
from autosaddler.v3.core.serde import record, session_result_from
from autosaddler.v3.prompting.models import (
    SessionRequest,
    SessionResult,
    SessionSpec,
    Usage,
    session_output_validation_error,
)
from autosaddler.v3.storage.local import LocalRunStore

ResultValidator = Callable[[SessionResult], str | None]


class SessionRetriesExhausted(RuntimeError):
    pass


class ModifiedPreparationFailure(SessionRetriesExhausted):
    """A failed preparation changed its isolated attempt and must be abandoned (``reject_changed_failure``)."""


class SessionRunner:
    def __init__(
        self,
        *,
        store: LocalRunStore,
        provider: AgentProvider,
        harness_space: HarnessSpace,
        run_invocation_id: str,
        timeouts: Mapping[str, float],
        retries: int = 2,
        retry_backoff_seconds: float = 0.0,
    ) -> None:
        if retries < 0:
            raise ValueError("Session retries cannot be negative")
        if not (math.isfinite(retry_backoff_seconds) and retry_backoff_seconds >= 0):
            raise ValueError("Session retry backoff must be nonnegative and finite")
        invalid_timeouts = sorted(kind for kind, value in timeouts.items() if not (math.isfinite(value) and value > 0))
        if invalid_timeouts:
            raise ValueError(f"Session timeouts must be positive and finite: {invalid_timeouts}")
        self.store = store
        self.provider = provider
        self.harness_space = harness_space
        self.run_invocation_id = run_invocation_id
        self.timeouts = dict(timeouts)
        self.retries = retries
        self.retry_backoff_seconds = retry_backoff_seconds

    def timeout(self, kind: str) -> float:
        if kind not in self.timeouts:
            raise ValueError(f"Unknown session kind: {kind}")
        return self.timeouts[kind]

    async def ensure(
        self,
        *,
        logical_operation_id: str,
        spec: SessionSpec,
        source_workspace: Path | None,
        metrics_context: Mapping[str, JsonValue] | None = None,
        mutation_session: MutationSession | None = None,
        result_validator: ResultValidator | None = None,
        reject_changed_failure: bool = False,
    ) -> SessionResult:
        """Return the session's result, running it only if no valid completed attempt is recorded.

        With ``reject_changed_failure`` (ParetoSaddler's preparation, as in the research branch), a failed or
        interrupted attempt records its workspace delta, and one that changed its workspace raises
        ``ModifiedPreparationFailure`` instead of being retried.
        """
        failed_events = [
            event
            for event in self.store.events_of_type("SessionFailed")
            if event.payload.get("logical_operation_id") == logical_operation_id
            and isinstance(event.payload.get("result"), Mapping)
        ]
        for failed in failed_events:
            self._record_budget(failed.operation_id, session_result_from(failed.payload["result"]))

        if reject_changed_failure:
            for failed in self.store.events_of_type("SessionFailed"):
                if failed.payload.get("logical_operation_id") == logical_operation_id:
                    delta = failed.payload.get("workspace_delta")
                    if isinstance(delta, Mapping) and delta.get("changed_paths"):
                        raise ModifiedPreparationFailure("Preparation failed after modifying its attempt")

        completed_failure: str | None = None
        completed_events = [
            event
            for event in self.store.events_of_type("SessionCompleted")
            if event.payload.get("logical_operation_id") == logical_operation_id
        ]
        for completed in reversed(completed_events):
            result = session_result_from(completed.payload.get("result"))
            completed_failure = session_failure_reason(result, spec)
            if completed_failure is None and result_validator is not None:
                completed_failure = result_validator(result)
            if completed_failure is not None:
                continue
            self._record_budget(logical_operation_id, result)
            return result

        starts = [
            event
            for event in self.store.events_of_type("SessionStarted")
            if event.payload.get("logical_operation_id") == logical_operation_id
        ]
        for started in starts:
            if (
                self.store.find("SessionCompleted", started.operation_id) is None
                and self.store.find("SessionFailed", started.operation_id) is None
            ):
                recovered = self._recover_started_attempt(
                    started=started,
                    logical_operation_id=logical_operation_id,
                    spec=spec,
                    mutation_session=mutation_session,
                    result_validator=result_validator,
                    reject_changed_failure=reject_changed_failure,
                )
                if recovered is not None:
                    return recovered

        max_attempts = self.retries + 1
        attempt = len(starts) + 1
        last_error = completed_failure or "session retry budget exhausted"
        while attempt <= max_attempts:
            session_id = sha256_digest(canonical_json({"operation_id": logical_operation_id, "attempt": attempt}))
            attempt_workspace = self.store.run_dir / "workspaces" / ".attempts" / session_id.removeprefix("sha256:")
            await asyncio.to_thread(prepare_session_attempt_workspace, source_workspace, attempt_workspace)
            attempt_operation = f"{logical_operation_id}:attempt:{attempt}"
            usage_context: dict[str, JsonValue] = {
                "run_invocation_id": self.run_invocation_id,
                "logical_operation_id": logical_operation_id,
                "session_id": session_id,
                "session_kind": spec.kind,
                "provider": type(self.provider).__name__,
                "attempt": attempt,
                **dict(metrics_context or {}),
            }
            usage_sink = EventModelUsageSink(
                store=self.store,
                attempt_operation_id=attempt_operation,
                context=usage_context,
            )
            request = SessionRequest(
                session_id=session_id,
                operation_id=attempt_operation,
                spec=spec,
                workspace=attempt_workspace,
                timeout_seconds=self.timeout(spec.kind),
                usage_observer=usage_sink.observe,
                trace_dir=(self.store.run_dir / "sessions" / session_id.removeprefix("sha256:")),
            )
            request_ref = self.store.write_json(
                f"sessions/{session_id.removeprefix('sha256:')}/request.json",
                {
                    "session_id": session_id,
                    "operation_id": request.operation_id,
                    "spec": record(spec),
                    "workspace": relative_workspace(self.store.run_dir, attempt_workspace),
                    "timeout_seconds": request.timeout_seconds,
                },
                kind="session-request",
            )
            self.store.append(
                "SessionStarted",
                attempt_operation,
                {
                    "logical_operation_id": logical_operation_id,
                    "session_id": session_id,
                    "attempt": attempt,
                    "request": record(request_ref),
                    "run_invocation_id": self.run_invocation_id,
                    **dict(metrics_context or {}),
                },
            )
            attempt_started = time.monotonic()
            mutation_delta: WorkspaceDelta | None = None
            try:
                result = await self.provider.run(request)
            except Exception as error:
                if reject_changed_failure:
                    if self.store.transition_hook_error is error:
                        raise
                    mutation_delta = self._capture_mutation_delta(mutation_session, attempt_workspace, attempt_operation)
                last_error = f"{type(error).__name__}: {error}"
                if not any(
                    event.payload.get("attempt_operation_id") == attempt_operation
                    for event in self.store.events_of_type("ModelUsageObserved")
                ):
                    usage_sink.observe(
                        Usage(
                            status="failed",
                            error_type=type(error).__name__,
                            usage_incomplete=True,
                        )
                    )
                self.store.append(
                    "SessionFailed",
                    attempt_operation,
                    {
                        "logical_operation_id": logical_operation_id,
                        "session_id": session_id,
                        "status": "failed",
                        "error": last_error,
                        "wall_seconds": time.monotonic() - attempt_started,
                        "usage_incomplete": True,
                        **dict(metrics_context or {}),
                        **({"workspace_delta": record(mutation_delta)} if mutation_delta is not None else {}),
                    },
                )
            else:
                result_ref = self.store.write_json(
                    f"sessions/{session_id.removeprefix('sha256:')}/result.json",
                    record(result),
                    kind="session-result",
                )
                last_error = session_failure_reason(result, spec)
                if last_error is None and result_validator is not None:
                    last_error = result_validator(result)
                observed_usage_sequences = {
                    event.payload.get("usage_sequence")
                    for event in self.store.events_of_type("ModelUsageObserved")
                    if event.payload.get("attempt_operation_id") == attempt_operation
                }
                for sequence, usage in enumerate(result.usage):
                    if sequence not in observed_usage_sequences:
                        usage_sink.observe_at(sequence, usage)
                if last_error is not None and not result.usage and not observed_usage_sequences:
                    usage_sink.observe(
                        Usage(
                            status=result.status if result.status != "completed" else "failed",
                            error_type="SessionResultError",
                            usage_incomplete=True,
                        )
                    )
                if usage_sink.write_errors:
                    self._record_observability_degradation(
                        attempt_operation=attempt_operation,
                        stage=(metrics_context or {}).get("stage", "unknown"),
                        errors=usage_sink.write_errors,
                    )
                if last_error is None or reject_changed_failure:
                    mutation_delta = self._capture_mutation_delta(
                        mutation_session,
                        attempt_workspace,
                        attempt_operation,
                    )
                    if last_error is None:
                        last_error = workspace_delta_failure_reason(result, mutation_delta)
                if last_error is None:
                    terminal_payload: dict[str, JsonValue] = {
                        "logical_operation_id": logical_operation_id,
                        "session_id": session_id,
                        "result": record(result),
                        "result_artifact": record(result_ref),
                        "wall_seconds": time.monotonic() - attempt_started,
                        **dict(metrics_context or {}),
                    }
                    if mutation_delta is not None:
                        terminal_payload["workspace_delta"] = record(mutation_delta)
                    self.store.append(
                        "SessionCompleted",
                        attempt_operation,
                        terminal_payload,
                    )
                    self._record_budget(logical_operation_id, result)
                    return result
                self._record_budget(attempt_operation, result)
                self.store.append(
                    "SessionFailed",
                    attempt_operation,
                    {
                        "logical_operation_id": logical_operation_id,
                        "session_id": session_id,
                        "status": result.status,
                        "error": last_error,
                        "result": record(result),
                        "result_artifact": record(result_ref),
                        "wall_seconds": time.monotonic() - attempt_started,
                        "usage_incomplete": usage_sink.observed_count > 0,
                        **(
                            {"workspace_delta": record(mutation_delta)}
                            if reject_changed_failure and mutation_delta is not None
                            else {}
                        ),
                        **dict(metrics_context or {}),
                    },
                )
            if usage_sink.write_errors:
                self._record_observability_degradation(
                    attempt_operation=attempt_operation,
                    stage=(metrics_context or {}).get("stage", "unknown"),
                    errors=usage_sink.write_errors,
                )
            if reject_changed_failure and mutation_delta is not None and mutation_delta.changed_paths:
                raise ModifiedPreparationFailure("Preparation failed after modifying its attempt")
            if attempt < max_attempts and self.retry_backoff_seconds:
                await asyncio.sleep(self.retry_backoff_seconds * (2 ** (attempt - 1)))
            attempt += 1
        raise SessionRetriesExhausted(f"Provider session failed after {max_attempts} attempts: {last_error}")

    def mutation_outcome(self, *, logical_operation_id: str, result: SessionResult) -> MutationOutcome:
        """Rebuild the recorded workspace delta of a completed mutation session."""
        completed = next(
            event
            for event in self.store.events_of_type("SessionCompleted")
            if event.payload.get("logical_operation_id") == logical_operation_id
        )
        raw_delta = completed.payload.get("workspace_delta")
        delta = None
        if isinstance(raw_delta, Mapping):
            raw_artifact = raw_delta.get("artifact")
            if not isinstance(raw_artifact, Mapping):
                raise TypeError("Workspace delta artifact must be an object")
            raw_paths = raw_delta.get("changed_paths")
            if not isinstance(raw_paths, list) or not all(isinstance(path, str) for path in raw_paths):
                raise TypeError("Workspace delta changed paths must be strings")
            delta = WorkspaceDelta(
                attempt_operation_id=str(raw_delta.get("attempt_operation_id", "")),
                changed_paths=tuple(raw_paths),
                artifact=ArtifactRef(
                    uri=str(raw_artifact.get("uri", "")),
                    kind=str(raw_artifact.get("kind", "")),
                    sha256=str(raw_artifact["sha256"]) if raw_artifact.get("sha256") is not None else None,
                    bytes=int(raw_artifact["bytes"]) if raw_artifact.get("bytes") is not None else None,
                ),
            )
        outcome = MutationOutcome(result=result, workspace_delta=delta)
        delta_error = workspace_delta_failure_reason(result, delta)
        if delta_error is not None:
            raise ValueError(delta_error)
        return outcome

    def _recover_started_attempt(
        self,
        *,
        started,
        logical_operation_id: str,
        spec: SessionSpec,
        mutation_session: MutationSession | None,
        result_validator: ResultValidator | None,
        reject_changed_failure: bool = False,
    ) -> SessionResult | None:
        session_id = str(started.payload.get("session_id") or "")
        result_path = self.store.run_dir / "sessions" / session_id.removeprefix("sha256:") / "result.json"
        if not result_path.is_file():
            interrupted_delta: WorkspaceDelta | None = None
            if reject_changed_failure:
                request_artifact = started.payload.get("request")
                if not isinstance(request_artifact, Mapping):
                    raise TypeError("Session request artifact must be an object")
                request_value = self.store.read_json(str(request_artifact.get("uri", "")))
                if not isinstance(request_value, Mapping):
                    raise TypeError("Session request must be an object")
                workspace = request_value.get("workspace")
                if not isinstance(workspace, str) or not workspace:
                    raise TypeError("Session request workspace must be a relative path")
                attempt_root = self.store.run_dir / workspace
                if attempt_root.is_dir():
                    interrupted_delta = self._capture_mutation_delta(
                        mutation_session, attempt_root, started.operation_id
                    )
            self.store.append(
                "SessionFailed",
                started.operation_id,
                {
                    "logical_operation_id": logical_operation_id,
                    "session_id": started.payload.get("session_id"),
                    "status": "interrupted",
                    "error": "Session start had no terminal event during replay",
                    "wall_seconds": 0.0,
                    "usage_incomplete": True,
                    **({"workspace_delta": record(interrupted_delta)} if interrupted_delta is not None else {}),
                },
            )
            if interrupted_delta is not None and interrupted_delta.changed_paths:
                raise ModifiedPreparationFailure("Interrupted preparation modified its attempt")
            return None
        result = session_result_from(self.store.read_json(result_path.relative_to(self.store.run_dir).as_posix()))
        result_ref = self.store.write_json(
            result_path.relative_to(self.store.run_dir).as_posix(),
            record(result),
            kind="session-result",
        )
        observed_usage_events = [
            event
            for event in self.store.events_of_type("ModelUsageObserved")
            if event.payload.get("attempt_operation_id") == started.operation_id
        ]
        observed_usage_sequences = {event.payload.get("usage_sequence") for event in observed_usage_events}
        recovered_sink: EventModelUsageSink | None = None
        if len(observed_usage_sequences) < len(result.usage):
            original_invocation_id = started.payload.get("run_invocation_id")
            if not isinstance(original_invocation_id, str) and observed_usage_events:
                original_invocation_id = observed_usage_events[0].payload.get("run_invocation_id")
            if not isinstance(original_invocation_id, str):
                original_invocation_id = self.run_invocation_id
            recovered_sink = EventModelUsageSink(
                store=self.store,
                attempt_operation_id=started.operation_id,
                context={
                    "run_invocation_id": original_invocation_id,
                    "logical_operation_id": logical_operation_id,
                    "session_id": session_id,
                    "session_kind": spec.kind,
                    "provider": type(self.provider).__name__,
                    "attempt": started.payload.get("attempt"),
                    **{
                        key: value
                        for key, value in started.payload.items()
                        if key in {"stage", "iteration", "candidate_id"}
                    },
                },
            )
            for sequence, usage in enumerate(result.usage):
                if sequence not in observed_usage_sequences:
                    recovered_sink.observe_at(sequence, usage)
        if recovered_sink is not None and recovered_sink.write_errors:
            self._record_observability_degradation(
                attempt_operation=started.operation_id,
                stage=started.payload.get("stage", "unknown"),
                errors=recovered_sink.write_errors,
            )
        recovery_error = session_failure_reason(result, spec)
        if recovery_error is None and result_validator is not None:
            recovery_error = result_validator(result)
        terminal_payload: dict[str, JsonValue] = {
            "logical_operation_id": logical_operation_id,
            "session_id": session_id,
            "result": record(result),
            "result_artifact": record(result_ref),
            "wall_seconds": 0.0,
            "recovered_from_result_artifact": True,
        }
        mutation_delta: WorkspaceDelta | None = None
        if recovery_error is None or reject_changed_failure:
            request_artifact = started.payload.get("request")
            if not isinstance(request_artifact, Mapping):
                raise TypeError("Session request artifact must be an object")
            request_value = self.store.read_json(str(request_artifact.get("uri", "")))
            if not isinstance(request_value, Mapping):
                raise TypeError("Session request must be an object")
            mutation_delta = self._capture_mutation_delta(
                mutation_session,
                self.store.run_dir / str(request_value.get("workspace", "")),
                started.operation_id,
            )
            if recovery_error is None:
                recovery_error = workspace_delta_failure_reason(result, mutation_delta)
        if mutation_delta is not None and (recovery_error is None or reject_changed_failure):
            terminal_payload["workspace_delta"] = record(mutation_delta)
        if recovery_error is None:
            self.store.append("SessionCompleted", started.operation_id, terminal_payload)
            self._record_budget(logical_operation_id, result)
            return result
        self._record_budget(started.operation_id, result)
        self.store.append(
            "SessionFailed",
            started.operation_id,
            {
                **terminal_payload,
                "status": result.status,
                "error": recovery_error,
                "usage_incomplete": False,
            },
        )
        if reject_changed_failure and mutation_delta is not None and mutation_delta.changed_paths:
            raise ModifiedPreparationFailure("Recovered preparation failed after modifying its attempt")
        return None

    def _capture_mutation_delta(
        self,
        session: MutationSession | None,
        attempt_workspace: Path,
        attempt_operation_id: str,
    ) -> WorkspaceDelta | None:
        if session is None:
            return None
        return self.harness_space.capture_attempt_delta(
            session,
            attempt_workspace,
            attempt_operation_id=attempt_operation_id,
        )

    def _record_budget(self, logical_operation_id: str, result: SessionResult) -> None:
        self.store.append(
            "BudgetUpdated",
            f"{logical_operation_id}:budget",
            {"source": "session", "logical_operation_id": logical_operation_id, "delta": record(result.cost)},
        )

    def _record_observability_degradation(
        self,
        *,
        attempt_operation: str,
        stage: JsonValue,
        errors: Sequence[str],
    ) -> None:
        self.store.append(
            "ObservabilityDegraded",
            f"{attempt_operation}:observability-degraded",
            {
                "run_invocation_id": self.run_invocation_id,
                "attempt_operation_id": attempt_operation,
                "stage": stage,
                "errors": list(errors),
            },
        )


def session_failure_reason(result: SessionResult, spec: SessionSpec) -> str | None:
    if result.status != "completed":
        return result.error or f"session ended with status {result.status}"
    if not result.raw_response.strip():
        return "session returned an empty final response"
    if result.structured_output is None:
        return "session completed without structured output"
    return session_output_validation_error(spec.output_schema, result.structured_output)


def workspace_delta_failure_reason(result: SessionResult, delta: WorkspaceDelta | None) -> str | None:
    output = result.structured_output
    if not isinstance(output, Mapping) or "changed_paths" not in output:
        return None
    declared = output.get("changed_paths")
    if not isinstance(declared, list) or any(not isinstance(path, str) for path in declared):
        return "Session output changed_paths must be a list of strings"
    observed = set(delta.changed_paths) if delta is not None else set()
    if set(declared) != observed:
        return (
            "Session output changed_paths do not match workspace delta: "
            f"declared={sorted(declared)!r}, observed={sorted(observed)!r}"
        )
    return None


def prepare_session_attempt_workspace(source: Path | None, destination: Path) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source is None:
        destination.mkdir()
        return

    if not source.is_dir():
        raise FileNotFoundError(f"Session source workspace does not exist: {source}")

    source_root = source.resolve()

    def ignore(path: str, names: list[str]) -> set[str]:
        current = Path(path).resolve()
        ignored: set[str] = set()
        if current == source_root:
            ignored.update({".git", ".github", ".claude", ".copilot", "AGENTS.md", "CLAUDE.md"})
        if current.name == ".autosaddler":
            ignored.update({"session_output.json", "session_output_schema.json"})
        return ignored.intersection(names)

    shutil.copytree(source, destination, symlinks=True, ignore=ignore)


def relative_workspace(run_dir: Path, workspace: Path) -> str:
    resolved = workspace.resolve()
    if not resolved.is_relative_to(run_dir):
        raise ValueError(f"Session workspace must be inside the run directory: {workspace}")
    return resolved.relative_to(run_dir).as_posix()
