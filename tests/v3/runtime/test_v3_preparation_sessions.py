"""ParetoSaddler's preparation sessions (``reject_changed_failure``) on a real Git harness space."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from test_v3_git_mutation import _harness

from autosaddler.v3.core.domain import Cost, canonical_json
from autosaddler.v3.core.ports import MutationContext
from autosaddler.v3.foundation.sessions import SessionRunner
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


def test_an_interrupted_attempt_with_a_corrupt_request_fails_instead_of_being_judged(tmp_path: Path) -> None:
    preparation = Preparation(tmp_path)
    with pytest.raises(AbruptStop):
        preparation.ensure(PreparationProvider("interrupted_edit"))
    started = preparation.store.events_of_type("SessionStarted")[0]
    request = preparation.store.run_dir / started.payload["request"]["uri"]
    request.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")

    with pytest.raises(TypeError, match="Session request must be an object"):
        preparation.ensure(PreparationProvider("edit"))
