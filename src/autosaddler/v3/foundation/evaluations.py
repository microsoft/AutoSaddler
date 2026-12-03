"""Evaluation runner: evaluates a harness version on tasks once, records it, and reuses it on resume.

Adapted from the V2 engine's private evaluation runtime so that any component can evaluate a harness
version. Behaviour, operation IDs and event payloads are kept identical to V2.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from autosaddler.v3.core.attempts import EventEvaluationAttemptSink
from autosaddler.v3.core.domain import Candidate, Case, Evaluation, sha256_digest
from autosaddler.v3.core.ports import EvaluationContext, Evaluator
from autosaddler.v3.core.serde import evaluation_from, record
from autosaddler.v3.storage.local import LocalRunStore

_ARTIFACT_PREFIX = {
    "train": "evaluations",
    "development": "quarantine/dev",
    "test": "post_optimization/test",
}


class EvaluationRunner:
    def __init__(
        self,
        *,
        store: LocalRunStore,
        evaluator: Evaluator,
        repetitions: int,
        run_invocation_id: str,
    ) -> None:
        if repetitions < 1:
            raise ValueError("Evaluation repetitions must be positive")
        self.store = store
        self.evaluator = evaluator
        self.repetitions = repetitions
        self.run_invocation_id = run_invocation_id

    async def ensure(
        self,
        *,
        logical_operation_id: str,
        candidate: Candidate,
        cases: Sequence[Case],
        purpose: str,
        iteration: int,
    ) -> Evaluation:
        """Return the evaluation, running it only if it has not been recorded as completed."""
        completed = self.store.find("EvaluationCompleted", logical_operation_id)
        if completed is not None:
            evaluation = evaluation_from(completed.payload.get("evaluation"))
            self._record_budget(logical_operation_id, evaluation)
            return evaluation
        split = cases[0].split if cases else None
        if split is None or any(case.split != split for case in cases):
            raise ValueError("Evaluation cases must be a non-empty single split")
        self.store.append(
            "EvaluationStarted",
            logical_operation_id,
            {
                "candidate_id": candidate.candidate_id,
                "case_ids": [case.case_id for case in cases],
                "split": split,
                "purpose": purpose,
                "iteration": iteration,
            },
        )
        evaluation_id = sha256_digest(logical_operation_id)
        artifact_prefix = _ARTIFACT_PREFIX[split]
        context = EvaluationContext(
            run_id=self.store.run_id,
            operation_id=logical_operation_id,
            iteration=iteration,
            purpose=cast(Any, purpose),
            split=split,
            repetitions=self.repetitions,
            capture_traces=split == "train",
            artifact_dir=self.store.run_dir / artifact_prefix / evaluation_id.removeprefix("sha256:"),
            attempt_sink=EventEvaluationAttemptSink(
                store=self.store,
                evaluation_operation_id=logical_operation_id,
                metrics_context={
                    "run_invocation_id": self.run_invocation_id,
                    "candidate_id": candidate.candidate_id,
                    "iteration": iteration,
                    "split": split,
                    "evaluation_purpose": purpose,
                },
            ),
        )
        evaluation = await self.evaluator.evaluate(candidate, cases, context)
        evaluation_ref = self.store.write_json(
            f"{artifact_prefix}/{evaluation.evaluation_id.removeprefix('sha256:')}/evaluation.json",
            record(evaluation),
            kind="evaluation",
        )
        self.store.append(
            "EvaluationCompleted",
            logical_operation_id,
            {"evaluation": record(evaluation), "artifact": record(evaluation_ref)},
        )
        self._record_budget(logical_operation_id, evaluation)
        return evaluation

    def _record_budget(self, logical_operation_id: str, evaluation: Evaluation) -> None:
        self.store.append(
            "BudgetUpdated",
            f"{logical_operation_id}:budget",
            {
                "source": "evaluation",
                "logical_operation_id": logical_operation_id,
                "attempted_rollouts": evaluation.attempted_rollouts,
                "valid_rollouts": evaluation.valid_rollouts,
            },
        )
