"""V1 parent selection over a Git harness: the selection session edits the workspace using candidate copies."""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
from pathlib import Path, PurePosixPath

from autosaddler.v3.core.domain import ArtifactRef, Case, Cost, Evaluation, Observation, canonical_json, sha256_digest
from autosaddler.v3.core.policies import (
    BudgetPolicy,
    FixedTaskSelectionPolicy,
    FullOnAcceptDevelopment,
    MatchedValidStrictImprovement,
    MeanDevelopmentRanking,
    PolicyBundle,
)
from autosaddler.v3.core.ports import ScenarioComponents
from autosaddler.v3.harness.git import GitHarnessSpace
from autosaddler.v3.methods.autosaddler import autosaddler_recipe
from autosaddler.v3.orchestrator import Orchestrator
from autosaddler.v3.plugins.fake import FakeEvidenceBuilder, FakePromptPack
from autosaddler.v3.providers.fake import FakeAgentProvider, PaidWorkLedger
from autosaddler.v3.storage.local import LocalRunStore

PROMPT = "agent/prompt.txt"


def _git(path: Path, *arguments: str) -> None:
    subprocess.run(["git", *arguments], cwd=path, text=True, capture_output=True, check=True)


class _PromptEvaluator:
    """Scores a case 1 when the candidate's prompt says ``good``."""

    def __init__(self, harness: GitHarnessSpace) -> None:
        self.harness = harness

    async def evaluate(self, candidate, cases, context) -> Evaluation:
        materialized = self.harness.materialize(candidate, "evaluate")
        try:
            good = (materialized.root / PROMPT).read_text().strip() == "good"
        finally:
            materialized.release()
        observations = []
        for case in cases:
            attempt_id, attempt_number = context.attempt_sink.start(
                candidate_id=candidate.candidate_id, case_id=case.case_id, repetition=0
            )
            observation = Observation.create(
                candidate_id=candidate.candidate_id,
                case_id=case.case_id,
                split=case.split,
                repetition=0,
                disposition="success" if good else "task_failure",
                score=1.0 if good else 0.0,
                evaluator_fingerprint="prompt:v1",
                attempts=attempt_number,
                cost=Cost(rollouts=1),
            )
            context.attempt_sink.complete(attempt_id, observation, Cost(rollouts=1))
            observations.append(observation)
        evaluation_id = sha256_digest(context.operation_id)
        return Evaluation(
            evaluation_id=evaluation_id,
            candidate_id=candidate.candidate_id,
            split=context.split,
            purpose=context.purpose,
            iteration=context.iteration,
            requested_case_ids=tuple(case.case_id for case in cases),
            observations=tuple(observations),
            artifact_dir=ArtifactRef(uri=f"evaluations/{evaluation_id.removeprefix('sha256:')}", kind="evaluation"),
        )


class _EditingProvider:
    """Diagnosis writes ``bad`` (declined); selection restores the seed's prompt from its read-only copy."""

    def __init__(self, ledger: PaidWorkLedger) -> None:
        self.inner = FakeAgentProvider(ledger)
        self.selection_contexts: list[dict] = []

    async def run(self, request):
        result = await self.inner.run(request)
        workspace = request.workspace
        output = dict(result.structured_output or {})
        if request.spec.kind == "diagnose_patch":
            (workspace / PROMPT).write_text("bad\n")
        elif request.spec.kind == "select":
            context = json.loads(request.spec.workspace_files["session_context.json"])
            self.selection_contexts.append(context)
            seed = next(item for item in context["candidates"] if item["status"] == "seed")
            shutil.copyfile(Path(seed["harness_root"]) / PROMPT, workspace / PROMPT)
            output["parent_candidate_ids"] = [context["latest_candidate_id"], seed["candidate_id"]]
            output["reasoning"] = "Reverted the declined prompt to the seed's version."
        return dataclasses.replace(result, structured_output=output, raw_response=canonical_json(output))


def test_the_selection_session_reverts_to_another_candidates_code_through_its_copy(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "agent").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / PROMPT).write_text("base\n")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "seed")
    run_dir = tmp_path / "run"
    store = LocalRunStore(run_dir=run_dir, run_id="git-latest-node")
    store.initialize(resolved_config={"schema_version": "autosaddler/v3"}, resolved_entities={})
    harness = GitHarnessSpace(
        source_repo=repo,
        base_revision="HEAD",
        store_root=run_dir / "candidates",
        worktree_root=run_dir / "worktrees",
        writable_paths=(PurePosixPath("agent"),),
    )
    scenario = ScenarioComponents(
        name="git-prompt",
        version="1",
        harness_space=harness,
        evaluator=_PromptEvaluator(harness),
        evidence_builder=FakeEvidenceBuilder(store),
        prompt_pack=FakePromptPack(target_component="instruction", improved_text="good"),
        train_cases=tuple(Case(f"train-{name}", "train", {}) for name in "abcd"),
        development_cases=(Case("dev-a", "development", {}),),
        required_capabilities=frozenset({"read_workspace", "edit_workspace"}),
    )
    policies = PolicyBundle(
        task_selection=FixedTaskSelectionPolicy(batch_size=2),
        gate=MatchedValidStrictImprovement(),
        development=FullOnAcceptDevelopment(),
        final_selection=MeanDevelopmentRanking(),
        budget=BudgetPolicy(max_rollouts=100, max_iterations=2),
    )
    provider = _EditingProvider(PaidWorkLedger(run_dir / "audit/paid.jsonl"))
    orchestrator = Orchestrator(
        store=store,
        scenario=scenario,
        provider=provider,
        recipe=autosaddler_recipe(policies, parent_selection="latest_node"),
        budget=policies.budget,
        session_timeouts={"select": 10, "diagnose_patch": 10, "reflect": 10},
    )

    orchestrator.run()

    seed = store.events_of_type("RunStarted")[0].payload["seed_candidate"]["candidate_id"]
    declined = store.events_of_type("AcceptanceDecided")[0].payload["child_candidate_id"]
    (context,) = provider.selection_contexts
    assert context["latest_candidate_id"] == declined
    assert [item["status"] for item in context["candidates"]] == ["seed", "declined"]
    prepared = store.events_of_type("HarnessPrepared")[0].payload
    # Restoring the seed's file reproduces the seed's tree, so the working harness is the seed itself.
    assert (prepared["status"], prepared["working_candidate_id"]) == ("prepared", seed)
    assert prepared["selection_parent_ids"] == [declined, seed]
    train_before = [
        e.payload for e in store.events_of_type("EvaluationStarted") if e.payload["purpose"] == "train_before"
    ]
    assert [item["candidate_id"] for item in train_before] == [seed, seed]
    # The read-only candidate copies are removed after the session.
    assert not list((run_dir / "worktrees").glob("inspect-*"))
