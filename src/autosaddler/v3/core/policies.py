from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from autosaddler.v3.core.domain import Candidate, Case, Evaluation, JsonValue, PatchVerdict


@dataclass(frozen=True, slots=True)
class TaskSelection:
    case_ids: tuple[str, ...]
    provenance: dict[str, JsonValue]

    def __post_init__(self) -> None:
        if not self.case_ids or len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("Task selections must contain unique case IDs")


class FixedTaskSelectionPolicy:
    def __init__(self, *, batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("Task-selection batch size must be positive")
        self.batch_size = batch_size

    def select(self, cases: Sequence[Case], iteration: int) -> TaskSelection:
        if not cases:
            raise ValueError("Cannot select from an empty training set")
        if iteration < 0:
            raise ValueError("Iteration cannot be negative")
        start = (iteration * self.batch_size) % len(cases)
        selected = tuple(cases[(start + offset) % len(cases)].case_id for offset in range(min(self.batch_size, len(cases))))
        return TaskSelection(
            case_ids=selected,
            provenance={"policy": "fixed", "iteration": iteration, "start": start},
        )


class EpochShuffledTaskSelectionPolicy:
    def __init__(self, *, batch_size: int, seed: int) -> None:
        if batch_size <= 0:
            raise ValueError("Task-selection batch size must be positive")
        self.batch_size = batch_size
        self.seed = seed

    def select(self, cases: Sequence[Case], iteration: int) -> TaskSelection:
        if not cases:
            raise ValueError("Cannot select from an empty training set")
        if iteration < 0:
            raise ValueError("Iteration cannot be negative")
        case_ids = tuple(case.case_id for case in cases)
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("Epoch-shuffled training cases must have unique IDs")
        epoch = 0
        remaining = list(_epoch_order(case_ids, seed=self.seed, epoch=epoch))
        selected: tuple[str, ...] = ()
        selected_epoch = 0
        selected_order: tuple[str, ...] = ()
        selected_segments: tuple[dict[str, JsonValue], ...] = ()
        for current_iteration in range(iteration + 1):
            batch: list[str] = []
            # The batch's epoch is the one its first case comes from; refill first so a batch starting on an epoch
            # boundary is labeled with the new epoch.
            if not remaining:
                epoch += 1
                remaining = list(_epoch_order(case_ids, seed=self.seed, epoch=epoch))
            batch_epoch = epoch
            batch_order = _epoch_order(case_ids, seed=self.seed, epoch=epoch)
            segments: dict[int, list[str]] = {}
            while len(batch) < min(self.batch_size, len(case_ids)):
                if not remaining:
                    epoch += 1
                    remaining = list(_epoch_order(case_ids, seed=self.seed, epoch=epoch))
                candidate_index = next(
                    index for index, candidate_id in enumerate(remaining) if candidate_id not in batch
                )
                candidate_id = remaining.pop(candidate_index)
                batch.append(candidate_id)
                segments.setdefault(epoch, []).append(candidate_id)
            if current_iteration == iteration:
                selected = tuple(batch)
                selected_epoch = batch_epoch
                selected_order = batch_order
                selected_segments = tuple(
                    {"epoch": segment_epoch, "case_ids": segment_case_ids}
                    for segment_epoch, segment_case_ids in segments.items()
                )
        return TaskSelection(
            case_ids=selected,
            provenance={
                "policy": "epoch_shuffled",
                "iteration": iteration,
                "seed": self.seed,
                "epoch": selected_epoch,
                "epoch_order": list(selected_order),
                "epoch_segments": list(selected_segments),
            },
        )


class V1EpochShuffledTaskSelectionPolicy:
    """The pre-V3 (V1) AutoSaddler sampler: GEPA's ``EpochShuffledBatchSampler``.

    One ``random.Random(seed)`` stream reshuffles the training cases at the start of every epoch, and iteration ``i``
    takes the slice starting at ``i * batch_size`` (modulo the epoch length). The V1 split files list training cases
    in sorted order and V1 shuffled their indices, so cases are sorted by ID first; with the same seed this reproduces
    V1's mini-batch sequence. GEPA padded an epoch whose length is not a multiple of the batch size by repeating its
    last cases, which puts one case twice in a batch; V3 batches hold unique cases, so the training-set size must be
    a multiple of the batch size.
    """

    def __init__(self, *, batch_size: int, seed: int) -> None:
        if batch_size <= 0:
            raise ValueError("Task-selection batch size must be positive")
        self.batch_size = batch_size
        self.seed = seed

    def select(self, cases: Sequence[Case], iteration: int) -> TaskSelection:
        if not cases:
            raise ValueError("Cannot select from an empty training set")
        if iteration < 0:
            raise ValueError("Iteration cannot be negative")
        case_ids = sorted(case.case_id for case in cases)
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("V1 epoch-shuffled training cases must have unique IDs")
        if len(case_ids) % self.batch_size:
            raise ValueError(
                f"V1 epoch shuffling needs a training-set size ({len(case_ids)}) that is a multiple of the batch size "
                f"({self.batch_size}); its padding would repeat a case within a batch"
            )
        rng = random.Random(self.seed)
        shuffled: list[str] = []
        epoch = -1
        start = 0
        for current_iteration in range(iteration + 1):
            base_index = current_iteration * self.batch_size
            current_epoch = 0 if epoch == -1 else base_index // len(shuffled)
            if not shuffled or current_epoch > epoch:
                epoch = current_epoch
                shuffled = list(case_ids)
                rng.shuffle(shuffled)
            start = base_index % len(shuffled)
        selected = tuple(shuffled[start : start + self.batch_size])
        return TaskSelection(
            case_ids=selected,
            provenance={
                "policy": "v1_epoch_shuffled",
                "iteration": iteration,
                "seed": self.seed,
                "epoch": epoch,
                "epoch_order": list(shuffled),
                "start": start,
            },
        )


def _epoch_order(case_ids: tuple[str, ...], *, seed: int, epoch: int) -> tuple[str, ...]:
    order = list(case_ids)
    random.Random(f"{seed}:{epoch}").shuffle(order)
    return tuple(order)


class MatchedValidStrictImprovement:
    def compare(self, parent: Evaluation, child: Evaluation) -> PatchVerdict:
        if parent.split != "train" or child.split != "train":
            raise ValueError("Acceptance may compare training evaluations only")
        if parent.requested_case_ids != child.requested_case_ids:
            raise ValueError("Parent and child must be evaluated on the identical ordered case set")
        parent_by_key = {(item.case_id, item.repetition): item for item in parent.observations}
        child_by_key = {(item.case_id, item.repetition): item for item in child.observations}
        if parent_by_key.keys() != child_by_key.keys():
            raise ValueError("Parent and child observations must have identical case/repetition keys")
        matched = [
            (key, parent_by_key[key], child_by_key[key])
            for key in sorted(parent_by_key)
            if parent_by_key[key].is_valid and child_by_key[key].is_valid
        ]
        if not matched:
            raise ValueError("Acceptance has no matched valid observations")
        before = sum(item.score for _, item, _ in matched if item.score is not None) / len(matched)
        after = sum(item.score for _, _, item in matched if item.score is not None) / len(matched)
        case_ids = tuple(dict.fromkeys(key[0] for key, _, _ in matched))
        accepted = after > before
        return PatchVerdict(
            before_score=before,
            after_score=after,
            compared_case_ids=case_ids,
            accepted=accepted,
            reason="strict matched-valid improvement" if accepted else "no strict matched-valid improvement",
        )


@dataclass(frozen=True, slots=True)
class DevelopmentDecision:
    evaluate: bool
    reason: str


class FullOnAcceptDevelopment:
    def decide(self, verdict: PatchVerdict) -> DevelopmentDecision:
        return DevelopmentDecision(
            evaluate=verdict.accepted,
            reason="candidate accepted on training" if verdict.accepted else "candidate declined on training",
        )


class MeanDevelopmentRanking:
    """The candidate with the highest mean development score.

    Ties go to the latest candidate (V2) or, with ``tie_break="earliest"``, to the earliest one, as in the pre-V3
    (V1) engine, which kept the first best program.
    """

    def __init__(self, *, tie_break: str = "latest") -> None:
        if tie_break not in ("latest", "earliest"):
            raise ValueError(f"Unknown development-ranking tie break: {tie_break}")
        self.tie_break = tie_break

    def select(self, candidates: Sequence[tuple[Candidate, Evaluation]]) -> tuple[Candidate, Evaluation]:
        if not candidates:
            raise ValueError("Ranking requires at least one development-evaluated candidate")
        for _, evaluation in candidates:
            if evaluation.split != "development" or evaluation.aggregate_score is None:
                raise ValueError("Ranking requires valid development aggregates")
        _, selected = max(
            enumerate(candidates),
            key=lambda indexed: (
                indexed[1][1].aggregate_score
                if indexed[1][1].aggregate_score is not None
                else float("-inf"),
                indexed[0] if self.tie_break == "latest" else -indexed[0],
            ),
        )
        return selected


ROLLOUT_SCOPES = ("all", "development")


@dataclass(frozen=True, slots=True)
class BudgetPolicy:
    """Iteration and rollout limits.

    ``rollout_scope`` says which rollouts count toward ``max_rollouts``: every evaluation attempt (``all``), or only
    development-set attempts (``development``), as the pre-V3 (V1) engine's ``max_metric_calls`` counted them.
    """

    max_rollouts: int
    max_iterations: int
    rollout_scope: str = "all"

    def __post_init__(self) -> None:
        if self.max_rollouts <= 0 or self.max_iterations <= 0:
            raise ValueError("Budget limits must be positive")
        if self.rollout_scope not in ROLLOUT_SCOPES:
            raise ValueError(f"Unknown rollout scope: {self.rollout_scope}")

    def counted_rollouts(self, *, attempted_rollouts: int, development_rollouts: int) -> int:
        return development_rollouts if self.rollout_scope == "development" else attempted_rollouts

    def allows_iteration(self, *, iteration: int, attempted_rollouts: int) -> bool:
        return iteration < self.max_iterations and attempted_rollouts < self.max_rollouts


@dataclass(frozen=True, slots=True)
class ScoreObjective:
    """The single objective: a higher score is better."""

    name = "score"


@dataclass(frozen=True, slots=True)
class PolicyBundle:
    """The policies a recipe's components use.

    ``objective`` says what "better" means; ``gate`` decides whether an iteration's change is kept (it compares the
    working harness and the change on the training batch); ``final_selection`` chooses what the run returns from the
    development-evaluated candidates. The default gate and final selection use the score objective; a method with
    another objective registers its own (see ``config.registry``).
    """

    task_selection: FixedTaskSelectionPolicy | EpochShuffledTaskSelectionPolicy | V1EpochShuffledTaskSelectionPolicy
    gate: MatchedValidStrictImprovement | Any
    development: FullOnAcceptDevelopment
    final_selection: MeanDevelopmentRanking | Any
    budget: BudgetPolicy
    objective: ScoreObjective | Any = field(default_factory=ScoreObjective)