"""A preparation session that fails after changing its workspace is abandoned, not retried (``reject_changed_failure``).

ParetoSaddler's preparation runs with ``reject_changed_failure``, as in the research branch: a failed attempt records
its workspace delta, and one that changed its isolated workspace raises ``ModifiedPreparationFailure`` instead of
being retried. These tests cover every path that decides it, on a real Git harness space: an attempt that returns a
failed result, one whose provider raises, the replay of a recorded failure, an attempt interrupted before its result
was written, and one whose result was written before it was recorded (ported from the research branch's
``test_git_mutation_engine.py``).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from test_v3_git_mutation import _harness

from autosaddler.v3.core.domain import Cost, canonical_json
from autosaddler.v3.core.ports import MutationContext
from autosaddler.v3.foundation.sessions import ModifiedPreparationFailure, SessionRetriesExhausted, SessionRunner
from autosaddler.v3.prompting.models import SessionRequest, SessionResult, SessionSpec
from autosaddler.v3.storage.local import LocalRunStore

OPERATION = "prep:iteration:1:preparation"
EDIT_PATH = "candidate/instructions.txt"


class AbruptStop(BaseException):
    """Stops the process mid-session, as a crash would: nothing records the attempt's end."""


class PreparationProvider:
    def __init__(self, behavior: str) -> None:
        self.behavior = behavior
        self.calls = 0

    async def run(self, request: SessionRequest) -> SessionResult:
        self.calls += 1
        edits = self.behavior in {"edit", "failed_edit", "exception_edit", "interrupted_edit"}
        if edits:
            (request.workspace / EDIT_PATH).write_text("prepared\n", encoding="utf-8")
        if self.behavior.startswith("interrupted"):
            raise AbruptStop
        if self.behavior == "exception_edit":
            raise RuntimeError("provider failed after editing")
        if self.behavior in {"failed_edit", "failed_unchanged"}:
            return SessionResult(
                status="failed",
                structured_output=None,
                raw_response="",
                tool_calls=(),
                usage=(),
                cost=Cost(sessions=1),
                error="preparation failed",
            )
        output = {"changed_paths": [EDIT_PATH] if edits else [], "rationale": "Prepared."}
        return SessionResult(
            status="completed",
            structured_output=output,
            raw_response=canonical_json(output),
            tool_calls=(),
            usage=(),
            cost=Cost(sessions=1),
        )


class Preparation:
    def __init__(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "run"
        self.store = LocalRunStore(run_dir=run_dir, run_id="prep")
        self.store.initialize(resolved_config={}, resolved_entities={})
        self.harness = _harness(tmp_path, run_dir)
        self.session = self.harness.begin_mutation(
            self.harness.seed(),
            MutationContext(
                iteration=1, patch_label="preparation", evidence=None, workspace_root=run_dir / "workspaces/prep"
            ),
        )

    def ensure(self, provider: PreparationProvider) -> SessionResult:
        runner = SessionRunner(
            store=self.store,
            provider=provider,
            harness_space=self.harness,
            run_invocation_id="invocation",
            timeouts={"prepare": 30.0},
            retries=1,
        )
        spec = SessionSpec(
            kind="prepare",
            system_context="",
            task_prompt="Prepare the current candidate.",
            skills={},
            output_schema={"type": "object"},
            workspace_files={},
            capabilities=frozenset({"read_workspace", "edit_workspace"}),
        )
        return asyncio.run(
            runner.ensure(
                logical_operation_id=OPERATION,
                spec=spec,
                source_workspace=self.session.workspace,
                mutation_session=self.session,
                reject_changed_failure=True,
            )
        )

    def failures(self) -> list[dict]:
        return [dict(event.payload) for event in self.store.events_of_type("SessionFailed")]


def _changed(failure: dict) -> list[str]:
    return list((failure.get("workspace_delta") or {}).get("changed_paths", []))


def test_a_failed_result_after_an_edit_is_abandoned_and_stays_abandoned(tmp_path: Path) -> None:
    preparation = Preparation(tmp_path)
    provider = PreparationProvider("failed_edit")

    with pytest.raises(ModifiedPreparationFailure):
        preparation.ensure(provider)
    assert provider.calls == 1
    assert _changed(preparation.failures()[0]) == [EDIT_PATH]

    # Replayed (a resumed run): the recorded failure that changed its workspace decides, without a new attempt.
    with pytest.raises(ModifiedPreparationFailure, match="modifying its attempt"):
        preparation.ensure(provider)
    assert provider.calls == 1
    assert len(preparation.store.events_of_type("SessionStarted")) == 1


def test_a_provider_error_after_an_edit_records_the_delta_and_is_not_retried(tmp_path: Path) -> None:
    preparation = Preparation(tmp_path)
    provider = PreparationProvider("exception_edit")

    with pytest.raises(ModifiedPreparationFailure):
        preparation.ensure(provider)

    assert provider.calls == 1
    (failure,) = preparation.failures()
    assert failure["error"] == "RuntimeError: provider failed after editing"
    assert _changed(failure) == [EDIT_PATH]


def test_an_unchanged_failure_is_retried(tmp_path: Path) -> None:
    preparation = Preparation(tmp_path)
    provider = PreparationProvider("failed_unchanged")

    with pytest.raises(SessionRetriesExhausted) as raised:
        preparation.ensure(provider)

    assert type(raised.value) is SessionRetriesExhausted
    assert provider.calls == 2
    assert all(_changed(failure) == [] for failure in preparation.failures())


@pytest.mark.parametrize(("behavior", "abandoned"), [("interrupted_edit", True), ("interrupted_noop", False)])
def test_an_attempt_interrupted_before_its_result_is_judged_by_its_workspace(
    tmp_path: Path, behavior: str, abandoned: bool
) -> None:
    preparation = Preparation(tmp_path)
    with pytest.raises(AbruptStop):
        preparation.ensure(PreparationProvider(behavior))

    resumed = PreparationProvider("edit")
    if abandoned:
        with pytest.raises(ModifiedPreparationFailure, match="Interrupted preparation"):
            preparation.ensure(resumed)
        assert resumed.calls == 0
    else:
        result = preparation.ensure(resumed)
        assert result.status == "completed" and resumed.calls == 1
    (interrupted,) = preparation.failures()
    assert interrupted["status"] == "interrupted"
    assert _changed(interrupted) == ([EDIT_PATH] if abandoned else [])


@pytest.mark.parametrize(
    ("behavior", "outcome"),
    [("edit", "completed"), ("failed_edit", "abandoned"), ("failed_unchanged", "retried")],
)
def test_an_attempt_whose_result_was_written_before_it_was_recorded_is_recovered(
    tmp_path: Path, behavior: str, outcome: str, monkeypatch
) -> None:
    preparation = Preparation(tmp_path)
    store = preparation.store
    write = store.write_json

    def interrupt_after_result(path, value, **options):
        written = write(path, value, **options)
        if str(path).endswith("/result.json"):
            raise RuntimeError("interrupted after the result artifact")
        return written

    monkeypatch.setattr(store, "write_json", interrupt_after_result)
    provider = PreparationProvider(behavior)
    with pytest.raises(RuntimeError, match="interrupted after the result artifact"):
        preparation.ensure(provider)
    monkeypatch.setattr(store, "write_json", write)

    if outcome == "completed":
        assert preparation.ensure(provider).status == "completed"
        completed = store.events_of_type("SessionCompleted")[0].payload
        assert completed["recovered_from_result_artifact"] is True
        assert completed["workspace_delta"]["changed_paths"] == [EDIT_PATH]
        assert provider.calls == 1
    elif outcome == "abandoned":
        with pytest.raises(ModifiedPreparationFailure, match="Recovered preparation"):
            preparation.ensure(provider)
        (failure,) = preparation.failures()
        assert failure["recovered_from_result_artifact"] is True and _changed(failure) == [EDIT_PATH]
        assert provider.calls == 1
    else:
        with pytest.raises(SessionRetriesExhausted) as raised:
            preparation.ensure(provider)
        assert type(raised.value) is SessionRetriesExhausted
        assert provider.calls == 2


def test_an_interrupted_attempt_with_a_corrupt_request_fails_instead_of_being_judged(tmp_path: Path) -> None:
    preparation = Preparation(tmp_path)
    with pytest.raises(AbruptStop):
        preparation.ensure(PreparationProvider("interrupted_edit"))
    started = preparation.store.events_of_type("SessionStarted")[0]
    request = preparation.store.run_dir / started.payload["request"]["uri"]
    request.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")

    with pytest.raises(TypeError, match="Session request must be an object"):
        preparation.ensure(PreparationProvider("edit"))


def _interrupt(preparation: Preparation, monkeypatch, *, after_result: bool) -> None:
    store = preparation.store
    if not after_result:
        with pytest.raises(AbruptStop):
            preparation.ensure(PreparationProvider("interrupted_edit"))
        return
    write = store.write_json

    def interrupt_after_result(path, value, **options):
        written = write(path, value, **options)
        if str(path).endswith("/result.json"):
            raise RuntimeError("interrupted after the result artifact")
        return written

    monkeypatch.setattr(store, "write_json", interrupt_after_result)
    with pytest.raises(RuntimeError, match="interrupted after the result artifact"):
        preparation.ensure(PreparationProvider("edit"))
    monkeypatch.setattr(store, "write_json", write)


@pytest.mark.parametrize("after_result", [False, True], ids=["before_result", "after_result"])
@pytest.mark.parametrize(
    ("workspace", "error"),
    [
        ("/tmp/elsewhere", "must be relative"),
        ("../elsewhere", "must be relative"),
        (None, "workspace must be a relative path"),
    ],
)
def test_a_recovered_attempt_reads_its_workspace_only_inside_the_run(
    tmp_path: Path, monkeypatch, after_result: bool, workspace: str | None, error: str
) -> None:
    preparation = Preparation(tmp_path)
    _interrupt(preparation, monkeypatch, after_result=after_result)
    started = preparation.store.events_of_type("SessionStarted")[0]
    request_path = preparation.store.run_dir / started.payload["request"]["uri"]
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if workspace is None:
        del request["workspace"]
    else:
        request["workspace"] = workspace
    request_path.write_text(json.dumps(request), encoding="utf-8")

    with pytest.raises((TypeError, ValueError), match=error):
        preparation.ensure(PreparationProvider("edit"))
