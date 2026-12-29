"""ParetoSaddler's objectives, its training screen and its archive, ported from the research branch.

Quality is an observation's score; cost is its task-agent cost (see ``cost``). The arithmetic, including the
numpy random-number use of the Bayesian bootstrap, is kept identical to the research branch so the same inputs give
the same joint support. numpy is imported only when a screen runs, so the rest of AutoSaddler does not need it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from autosaddler.v3.core.domain import Candidate, Evaluation, PatchVerdict

PARETO_DECISION_SCHEMA_VERSION = "autosaddler-pareto-decision/v1"

# Per (case_id, repetition): (score, task-agent cost).
ObjectiveRuns = tuple[tuple[tuple[float, float], ...], ...]


@dataclass(frozen=True, slots=True)
class ParetoScreenParameters:
    repetitions: int
    draws: int = 10_000
    rng_seed: int = 42
    max_accuracy_drop: float = 0.10
    joint_support_threshold: float = 0.70

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("repetitions", self.repetitions, 1),
            ("draws", self.draws, 1),
            ("rng_seed", self.rng_seed, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"Pareto {name} must be an integer >= {minimum}")
        for name, value in (
            ("max_accuracy_drop", self.max_accuracy_drop),
            ("joint_support_threshold", self.joint_support_threshold),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Pareto {name} must be a finite number")
        if self.max_accuracy_drop < 0:
            raise ValueError("Pareto max_accuracy_drop must be nonnegative")
        if not 0 <= self.joint_support_threshold <= 1:
            raise ValueError("Pareto joint_support_threshold must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class ParetoScreenResult(PatchVerdict):
    """A training promotion decision with mean task-agent costs."""

    before_cost: float
    after_cost: float
    parameters: ParetoScreenParameters
    samples_per_arm: int
    joint_support: float


def objective_runs(
    evaluation: Evaluation,
    repetitions: int,
    costs: Mapping[tuple[str, int], float],
) -> ObjectiveRuns:
    """The evaluation's (score, cost) pairs per case and repetition; every observation must be valid and priced."""
    if not evaluation.requested_case_ids:
        raise ValueError("Pareto evaluation requires at least one case")
    expected = {(case_id, repetition) for case_id in evaluation.requested_case_ids for repetition in range(repetitions)}
    by_key: dict[tuple[str, int], tuple[float, float]] = {}
    for observation in evaluation.observations:
        if not observation.is_valid:
            raise ValueError("Pareto evaluations require every observation to be valid")
        if type(observation.repetition) is not int:
            raise ValueError("Pareto repetition IDs must be integers")
        score = observation.score
        cost = costs.get((observation.case_id, observation.repetition))
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
            raise ValueError("Pareto observation score must be a number in [0, 1]")
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost <= 0:
            raise ValueError(
                f"Pareto observation {observation.case_id}/{observation.repetition} has no positive task-agent cost; "
                "its attempt recorded no task-agent usage, or some of it was incomplete"
            )
        by_key[(observation.case_id, observation.repetition)] = (score, cost)
    if by_key.keys() != expected:
        raise ValueError("Pareto evaluation must cover exactly the configured case/repetition IDs")
    return tuple(
        tuple(by_key[(case_id, repetition)] for repetition in range(repetitions))
        for case_id in evaluation.requested_case_ids
    )


def mean_cost(runs: ObjectiveRuns) -> float:
    cost = math.fsum(math.fsum(cost / len(task) for _, cost in task) / len(runs) for task in runs)
    if not math.isfinite(cost) or cost <= 0:
        raise ValueError("Pareto mean cost must be finite and positive")
    return cost


def dominates(first: tuple[float, float], second: tuple[float, float]) -> bool:
    """Compare (mean score, mean cost) pairs: higher score and lower cost are better."""
    first_score, first_cost = first
    second_score, second_cost = second
    return (
        first_score >= second_score
        and first_cost <= second_cost
        and (first_score > second_score or first_cost < second_cost)
    )


def pareto_front(
    members: Sequence[tuple[Candidate, Evaluation, ObjectiveRuns]],
) -> tuple[tuple[Candidate, Evaluation, float, float], ...]:
    """The nondominated candidates, in the supplied (creation) order, with their score and mean cost.

    Repeated identities keep their first position and must agree on objectives. Distinct identities with equal
    objectives stay separate archive members.
    """
    if not members:
        raise ValueError("Pareto archive requires development-evaluated candidates")
    case_ids = members[0][1].requested_case_ids
    unique: dict[str, tuple[Candidate, Evaluation, tuple[float, float]]] = {}
    for candidate, evaluation, runs in members:
        if evaluation.split != "development" or evaluation.candidate_id != candidate.candidate_id:
            raise ValueError("Pareto archive requires matching candidate development evaluations")
        if evaluation.requested_case_ids != case_ids:
            raise ValueError("Pareto archive requires identical ordered development case sets")
        score = evaluation.aggregate_score
        assert score is not None
        summary = (score, mean_cost(runs))
        if candidate.candidate_id in unique:
            if unique[candidate.candidate_id][2] != summary:
                raise ValueError("Repeated Pareto candidate identity has conflicting objectives")
            continue
        unique[candidate.candidate_id] = (candidate, evaluation, summary)
    return tuple(
        (candidate, evaluation, summary[0], summary[1])
        for candidate, evaluation, summary in unique.values()
        if not any(dominates(other, summary) for _, _, other in unique.values())
    )


def screen(
    parent: Evaluation,
    child: Evaluation,
    parent_runs: ObjectiveRuns,
    child_runs: ObjectiveRuns,
    parameters: ParetoScreenParameters,
) -> ParetoScreenResult:
    """The Bayesian bootstrap screen: promote the child if, with enough joint support, it is promising (more
    accurate or cheaper) and safe (it loses at most ``max_accuracy_drop`` accuracy)."""
    import numpy as np

    if parent.purpose != "train_before" or child.purpose != "train_after":
        raise ValueError("Pareto screening requires train_before and train_after evaluations")
    if parent.iteration != child.iteration or parent.requested_case_ids != child.requested_case_ids:
        raise ValueError("Pareto screening requires the same iteration and identical ordered case sets")
    before_score = parent.aggregate_score
    after_score = child.aggregate_score
    assert before_score is not None and after_score is not None
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            rng = np.random.default_rng(parameters.rng_seed)
            before_accuracy, before_cost = _bootstrap_arm(np, parent_runs, parameters, rng)
            after_accuracy, after_cost = _bootstrap_arm(np, child_runs, parameters, rng)
            accuracy_delta = after_accuracy - before_accuracy
            cost_delta_ratio = (after_cost - before_cost) / before_cost
    except FloatingPointError as error:
        raise ValueError("Pareto objective magnitudes exceed finite screening arithmetic") from error
    tolerance = np.finfo(float).eps * 8
    promising = (accuracy_delta > tolerance) | (cost_delta_ratio < -tolerance)
    safe = accuracy_delta >= -parameters.max_accuracy_drop - tolerance * max(1.0, parameters.max_accuracy_drop)
    joint_support = float(np.mean(promising & safe))
    threshold = parameters.joint_support_threshold
    accepted = joint_support >= threshold
    return ParetoScreenResult(
        before_score=before_score,
        after_score=after_score,
        compared_case_ids=parent.requested_case_ids,
        accepted=accepted,
        reason=(
            f"joint support {joint_support:.4f} "
            f"{'meets' if accepted else 'is below'} threshold {threshold:.4f} "
            f"for promising movement with max accuracy drop {parameters.max_accuracy_drop:.4f}"
        ),
        before_cost=mean_cost(parent_runs),
        after_cost=mean_cost(child_runs),
        parameters=parameters,
        samples_per_arm=len(parent.observations),
        joint_support=joint_support,
    )


def _bootstrap_arm(np: Any, runs: ObjectiveRuns, parameters: ParetoScreenParameters, rng: Any) -> tuple[Any, Any]:
    task_draws = []
    for task in runs:
        weights = rng.dirichlet(np.ones(parameters.repetitions), parameters.draws)
        task_draws.append(weights @ np.asarray(task))
    mean_draws = np.mean(task_draws, axis=0)
    return mean_draws[:, 0], mean_draws[:, 1]
