from __future__ import annotations

import pytest

from autosaddler.v3.core.domain import ArtifactRef, Candidate, Case, Evaluation, Observation
from autosaddler.v3.core.policies import MatchedValidStrictImprovement, MeanDevelopmentRanking

CANDIDATE = "sha256:" + "a" * 64


def observation(case_id: str, score: float | None, disposition: str, candidate_id: str) -> Observation:
    return Observation.create(
        candidate_id=candidate_id,
        case_id=case_id,
        split="train",
        repetition=0,
        disposition=disposition,  # type: ignore[arg-type]
        score=score,
        evaluator_fingerprint="fake:v1",
    )


def evaluation(candidate_id: str, values: tuple[Observation, ...], purpose: str) -> Evaluation:
    return Evaluation(
        evaluation_id=f"eval-{purpose}-{candidate_id[-1]}",
        candidate_id=candidate_id,
        split="train",
        purpose=purpose,  # type: ignore[arg-type]
        iteration=0,
        requested_case_ids=("case-a", "case-b", "case-c"),
        observations=values,
        artifact_dir=ArtifactRef(uri=f"evaluations/{purpose}", kind="evaluation"),
    )


def test_matched_policy_pairs_by_identity_and_excludes_invalid_results() -> None:
    child_id = "sha256:" + "b" * 64
    parent = evaluation(
        CANDIDATE,
        (
            observation("case-a", 0.0, "task_failure", CANDIDATE),
            observation("case-b", 1.0, "success", CANDIDATE),
            observation("case-c", None, "execution_error", CANDIDATE),
        ),
        "train_before",
    )
    child = evaluation(
        child_id,
        (
            observation("case-b", 1.0, "success", child_id),
            observation("case-c", 1.0, "success", child_id),
            observation("case-a", 1.0, "success", child_id),
        ),
        "train_after",
    )

    verdict = MatchedValidStrictImprovement().compare(parent, child)

    assert verdict.compared_case_ids == ("case-a", "case-b")
    assert verdict.before_score == 0.5
    assert verdict.after_score == 1.0
    assert verdict.accepted


def test_matched_policy_rejects_different_batches() -> None:
    child_id = "sha256:" + "b" * 64
    parent = evaluation(
        CANDIDATE,
        tuple(observation(case, 0.0, "task_failure", CANDIDATE) for case in ("case-a", "case-b", "case-c")),
        "train_before",
    )
    child = Evaluation(
        evaluation_id="different",
        candidate_id=child_id,
        split="train",
        purpose="train_after",
        iteration=0,
        requested_case_ids=("case-a",),
        observations=(observation("case-a", 1.0, "success", child_id),),
        artifact_dir=ArtifactRef(uri="evaluations/different", kind="evaluation"),
    )

    with pytest.raises(ValueError, match="identical ordered case set"):
        MatchedValidStrictImprovement().compare(parent, child)


def test_development_ranking_prefers_latest_candidate_on_tie() -> None:
    candidate_ids = ("sha256:" + "a" * 64, "sha256:" + "b" * 64)
    ranked = []
    for iteration, candidate_id in enumerate(candidate_ids):
        candidate = Candidate(
            candidate_id=candidate_id,
            parent_ids=(),
            space="fake",
            artifact=ArtifactRef(uri=f"candidates/{candidate_id[-1]}", kind="candidate"),
        )
        evaluation = Evaluation(
            evaluation_id=f"dev-{iteration}",
            candidate_id=candidate_id,
            split="development",
            purpose="development",
            iteration=iteration,
            requested_case_ids=("dev-a",),
            observations=(
                Observation.create(
                    candidate_id=candidate_id,
                    case_id="dev-a",
                    split="development",
                    repetition=0,
                    disposition="success",
                    score=1.0,
                    evaluator_fingerprint="fake:v1",
                ),
            ),
            artifact_dir=ArtifactRef(uri=f"evaluations/dev-{iteration}", kind="evaluation"),
        )
        ranked.append((candidate, evaluation))

    selected, _ = MeanDevelopmentRanking().select(ranked)

    assert selected.candidate_id == candidate_ids[-1]


def test_epoch_shuffled_is_seeded_replayable_without_consuming_boundary_duplicates() -> None:
    from autosaddler.v3.core.policies import EpochShuffledTaskSelectionPolicy

    cases = tuple(Case(f"case-{index}", "train", {}) for index in range(5))
    first = EpochShuffledTaskSelectionPolicy(batch_size=3, seed=17)
    replay = EpochShuffledTaskSelectionPolicy(batch_size=3, seed=17)

    selections = [first.select(cases, iteration) for iteration in range(4)]
    replayed = [replay.select(cases, iteration) for iteration in range(4)]

    assert selections == replayed
    assert all(len(selection.case_ids) == 3 for selection in selections)
    assert all(len(set(selection.case_ids)) == 3 for selection in selections)
    assert selections[0].provenance["policy"] == "epoch_shuffled"
    assert selections[0].provenance["seed"] == 17
    assert selections[0].provenance["epoch"] == 0
    assert "epoch_order" in selections[0].provenance
    consumed_by_epoch: dict[int, list[str]] = {}
    for selection in selections:
        for segment in selection.provenance["epoch_segments"]:
            consumed_by_epoch.setdefault(segment["epoch"], []).extend(segment["case_ids"])
    assert consumed_by_epoch[0] == selections[0].provenance["epoch_order"]
    assert set(consumed_by_epoch[1]) == {case.case_id for case in cases}
    assert len(consumed_by_epoch[1]) == len(cases)


def test_epoch_shuffled_uses_complete_small_training_set_without_duplicates() -> None:
    from autosaddler.v3.core.policies import EpochShuffledTaskSelectionPolicy

    cases = tuple(Case(f"case-{index}", "train", {}) for index in range(2))
    selection = EpochShuffledTaskSelectionPolicy(batch_size=4, seed=3).select(cases, 0)

    assert set(selection.case_ids) == {"case-0", "case-1"}
    assert len(selection.case_ids) == 2

def _ranked_ties() -> tuple[tuple[str, ...], list]:
    candidate_ids = ("sha256:" + "a" * 64, "sha256:" + "b" * 64)
    ranked = []
    for iteration, candidate_id in enumerate(candidate_ids):
        candidate = Candidate(
            candidate_id=candidate_id,
            parent_ids=(),
            space="fake",
            artifact=ArtifactRef(uri=f"candidates/{candidate_id[-1]}", kind="candidate"),
        )
        observation_value = Observation.create(
            candidate_id=candidate_id,
            case_id="dev-a",
            split="development",
            repetition=0,
            disposition="success",
            score=1.0,
            evaluator_fingerprint="fake:v1",
        )
        evaluation_value = Evaluation(
            evaluation_id=f"dev-{iteration}",
            candidate_id=candidate_id,
            split="development",
            purpose="development",
            iteration=iteration,
            requested_case_ids=("dev-a",),
            observations=(observation_value,),
            artifact_dir=ArtifactRef(uri=f"evaluations/dev-{iteration}", kind="evaluation"),
        )
        ranked.append((candidate, evaluation_value))
    return candidate_ids, ranked


def test_development_ranking_can_prefer_the_earliest_candidate_on_tie_as_v1_did() -> None:
    candidate_ids, ranked = _ranked_ties()

    selected, _ = MeanDevelopmentRanking(tie_break="earliest").select(ranked)

    assert selected.candidate_id == candidate_ids[0]
    with pytest.raises(ValueError, match="tie break"):
        MeanDevelopmentRanking(tie_break="random")


# The 30 Terminal-Bench 2.0 training tasks, and the first mini-batches of the pre-V3 reference run
# (Meta-ARE/autosaddler_tbench2/20261106-155539, seed 42, batch size 3), as its run log resolved them.
TB2_TRAIN = (
    "bn-fit-modify build-pmars code-from-image constraints-scheduling crack-7z-hash extract-elf "
    "filter-js-from-html fix-code-vulnerability gcode-to-text git-leak-recovery git-multibranch hf-model-inference "
    "make-doom-for-mips make-mips-interpreter mcmc-sampling-stan model-extraction-relu-logits "
    "modernize-scientific-stack mteb-leaderboard multi-source-data-merger overfull-hbox polyglot-c-py "
    "protein-assembly pypi-server regex-log schemelike-metacircular-eval sparql-university sqlite-db-truncate "
    "train-fasttext winning-avg-corewars write-compressor"
).split()
V1_REFERENCE_BATCHES = {
    0: {"overfull-hbox", "mcmc-sampling-stan", "git-multibranch"},
    1: {"sqlite-db-truncate", "pypi-server", "filter-js-from-html"},
    2: {"extract-elf", "make-doom-for-mips", "hf-model-inference"},
    10: {"mcmc-sampling-stan", "regex-log", "model-extraction-relu-logits"},
}


def test_v1_epoch_shuffled_reproduces_the_reference_runs_minibatches_in_any_case_order() -> None:
    from autosaddler.v3.core.policies import V1EpochShuffledTaskSelectionPolicy

    policy = V1EpochShuffledTaskSelectionPolicy(batch_size=3, seed=42)
    # The V3 manifest groups tasks by category; the policy must not depend on that order.
    grouped = tuple(Case(case_id, "train", {}) for case_id in sorted(TB2_TRAIN, key=lambda item: item[::-1]))

    selections = [policy.select(grouped, iteration) for iteration in range(20)]

    for iteration, expected in V1_REFERENCE_BATCHES.items():
        assert set(selections[iteration].case_ids) == expected
    assert {case_id for selection in selections[:10] for case_id in selection.case_ids} == set(TB2_TRAIN)
    assert selections[9].provenance["epoch"] == 0
    assert selections[10].provenance["epoch"] == 1
    assert selections[10].provenance["policy"] == "v1_epoch_shuffled"


def test_v1_epoch_shuffled_rejects_a_set_that_its_padding_would_repeat_within_a_batch() -> None:
    from autosaddler.v3.core.policies import V1EpochShuffledTaskSelectionPolicy

    cases = tuple(Case(f"case-{index}", "train", {}) for index in range(5))

    with pytest.raises(ValueError, match="multiple of the batch size"):
        V1EpochShuffledTaskSelectionPolicy(batch_size=3, seed=0).select(cases, 0)


def test_epoch_shuffled_labels_a_batch_with_the_epoch_of_its_first_case() -> None:
    from autosaddler.v3.core.policies import EpochShuffledTaskSelectionPolicy

    cases = tuple(Case(f"case-{index}", "train", {}) for index in range(6))
    policy = EpochShuffledTaskSelectionPolicy(batch_size=3, seed=5)

    assert [policy.select(cases, iteration).provenance["epoch"] for iteration in range(5)] == [0, 0, 1, 1, 2]
    assert policy.select(cases, 2).provenance["epoch_order"] == policy.select(cases, 3).provenance["epoch_order"]


def test_budget_can_count_only_development_rollouts() -> None:
    from autosaddler.v3.core.policies import BudgetPolicy

    every = BudgetPolicy(max_rollouts=10, max_iterations=5)
    development = BudgetPolicy(max_rollouts=10, max_iterations=5, rollout_scope="development")

    assert every.counted_rollouts(attempted_rollouts=12, development_rollouts=4) == 12
    assert development.counted_rollouts(attempted_rollouts=12, development_rollouts=4) == 4
    with pytest.raises(ValueError, match="rollout scope"):
        BudgetPolicy(max_rollouts=10, max_iterations=5, rollout_scope="train")
