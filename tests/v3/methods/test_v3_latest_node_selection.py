"""AutoSaddler with V1's parent selection: the tasks first, then a session that prepares the latest gated candidate."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from autosaddler.v3.config import registry as registry_module
from autosaddler.v3.config.registry import build_runtime, default_registry
from autosaddler.v3.core.domain import canonical_json
from autosaddler.v3.providers.fake import FakeAgentProvider

REPO_ROOT = Path(__file__).parents[3]


def _config(tmp_path: Path, *, max_iterations: int = 2, max_rollouts: int = 100, rollout_scope: str | None = None):
    value = yaml.safe_load((REPO_ROOT / "configs/v3/local_template.yaml").read_text())
    value["method"]["settings"] = {"parent_selection": "latest_node"}
    # Six training cases in batches of two: no iteration repeats an earlier candidate/case evaluation, which the fake
    # ledger would report as duplicate paid work.
    value["scenario"]["settings"]["train_case_ids"] = [f"train-{name}" for name in "abcdef"]
    value["optimization"]["budget"] = {"max_rollouts": max_rollouts, "max_iterations": max_iterations}
    if rollout_scope is not None:
        value["optimization"]["budget"]["rollout_scope"] = rollout_scope
    value["storage"]["run_root"] = str(tmp_path / "runs")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


class _ScriptedProvider:
    """The fake provider, with scripted diagnosis updates and selection updates."""

    def __init__(self, inner: FakeAgentProvider, *, diagnosis: str | None, selection: str | None) -> None:
        self.inner = inner
        self.diagnosis = diagnosis
        self.selection = selection

    async def run(self, request):
        result = await self.inner.run(request)
        output = dict(result.structured_output or {})
        if request.spec.kind == "diagnose_patch" and self.diagnosis is not None:
            output["updates"] = {"instruction": self.diagnosis}
        elif request.spec.kind == "select" and self.selection is not None:
            output["updates"] = {"instruction": self.selection}
        else:
            return result
        return dataclasses.replace(result, structured_output=output, raw_response=canonical_json(output))


def _runtime(tmp_path: Path, *, diagnosis: str | None = None, selection: str | None = None, **config):
    registry = default_registry()
    registry.providers["fake"] = lambda *, ledger, settings: _ScriptedProvider(
        FakeAgentProvider(ledger), diagnosis=diagnosis, selection=selection
    )
    return build_runtime(_config(tmp_path, **config), run_id="latest-node", registry=registry)


def _session_context(store, logical_suffix: str) -> dict:
    started = next(
        event
        for event in store.events_of_type("SessionStarted")
        if str(event.payload["logical_operation_id"]).endswith(logical_suffix)
    )
    request = store.read_json(started.payload["request"]["uri"])
    return json.loads(request["spec"]["workspace_files"]["session_context.json"])


def _payloads(store, event_type: str) -> list[dict]:
    return [dict(event.payload) for event in store.events_of_type(event_type)]


def test_tasks_come_first_and_the_first_iteration_has_no_selection_session(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    runtime.orchestrator.run()
    store = runtime.store

    recipe = store.read_json("resolved/recipe.json")
    assert recipe["iteration"][:2] == [
        {"component": "fixed_batch", "role": "training_tasks"},
        {"component": "latest_node_preparation", "role": "working_harness"},
    ]
    assert recipe["parameters"] == {"parent_selection": "latest_node"}
    kinds = [
        str(event.payload["logical_operation_id"]).rsplit(":", 1)[-1]
        for event in store.events_of_type("SessionStarted")
    ]
    assert "evolve" not in kinds
    assert not any(
        ":iteration:0:select" in str(e.payload["logical_operation_id"]) for e in store.events_of_type("SessionStarted")
    )

    # Iteration 0 accepts the improved child; iteration 1's selection starts from it and sees the batch.
    child = _payloads(store, "AcceptanceDecided")[0]["child_candidate_id"]
    selection = _session_context(store, ":iteration:1:select")
    assert selection["latest_candidate_id"] == child
    assert selection["train_case_ids"] == ["train-c", "train-d"]
    assert [item["status"] for item in selection["candidates"]] == ["seed", "accepted"]
    assert all(item["harness_root"] for item in selection["candidates"])
    assert selection["selection_mode"] == "latest_node"
    assert _session_context(store, ":iteration:0:diagnose-patch")["selection_mode"] == "latest_node"
    prepared = _payloads(store, "HarnessPrepared")
    assert [(item["iteration"], item["status"], item["working_candidate_id"]) for item in prepared] == [
        (1, "unchanged", child)
    ]
    # The inspection copies are released after the session.
    assert not list((store.run_dir / "materialized").glob("inspect-*"))


def test_a_declined_candidate_is_the_next_starting_point_but_not_the_accepted_state(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, diagnosis="worse")
    runtime.orchestrator.run()
    store = runtime.store

    seed = _payloads(store, "RunStarted")[0]["seed_candidate"]["candidate_id"]
    verdict = _payloads(store, "AcceptanceDecided")[0]
    declined = verdict["child_candidate_id"]
    assert verdict["verdict"]["accepted"] is False
    selection = _session_context(store, ":iteration:1:select")
    assert selection["latest_candidate_id"] == declined
    assert [item["status"] for item in selection["candidates"]] == ["seed", "declined"]
    train_before = [item for item in _payloads(store, "EvaluationStarted") if item["purpose"] == "train_before"]
    assert [item["candidate_id"] for item in train_before] == [seed, declined]
    completions = _payloads(store, "IterationCompleted")
    assert [item["resulting_candidate_id"] for item in completions] == [seed, seed]


def test_the_selection_session_can_prepare_a_new_working_harness(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, diagnosis="worse", selection="improved")
    runtime.orchestrator.run()
    store = runtime.store

    prepared = _payloads(store, "HarnessPrepared")[0]
    assert prepared["status"] == "prepared"
    finalized = [item for item in _payloads(store, "CandidateFinalized") if item.get("kind") == "selection"]
    assert [item["candidate"]["candidate_id"] for item in finalized] == [prepared["working_candidate_id"]]
    train_before = [item for item in _payloads(store, "EvaluationStarted") if item["purpose"] == "train_before"]
    assert train_before[-1]["candidate_id"] == prepared["working_candidate_id"]
    # The prepared harness passes every task, so the iteration ends before a patch.
    assert _payloads(store, "IterationCompleted")[-1]["outcome"] == "no_training_failures"


def test_resume_does_not_rerun_a_recorded_preparation(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, diagnosis="worse", selection="improved")
    runtime.orchestrator.run()
    sessions = len(runtime.store.events_of_type("SessionStarted"))

    resumed = _runtime(tmp_path, diagnosis="worse", selection="improved")
    resumed.orchestrator.run()

    assert len(resumed.store.events_of_type("SessionStarted")) == sessions
    assert len(resumed.store.events_of_type("HarnessPrepared")) == 1


@pytest.mark.parametrize(("rollout_scope", "iterations"), [(None, 1), ("development", 3)])
def test_a_development_rollout_budget_ignores_training_rollouts(tmp_path: Path, rollout_scope, iterations) -> None:
    # The seed's development evaluation uses 2 rollouts; each declined or rejected iteration only training rollouts.
    runtime = _runtime(tmp_path, diagnosis="worse", max_iterations=3, max_rollouts=5, rollout_scope=rollout_scope)
    runtime.orchestrator.run()

    assert len(runtime.store.events_of_type("IterationStarted")) == iterations
    policies = runtime.store.read_json("resolved/policies.json")
    assert policies["budget"].get("rollout_scope") == rollout_scope


def test_a_prompt_pack_without_the_selection_session_fails_before_paid_work(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    original = runtime.scenario.prompt_pack.session

    def without_select(kind, context):
        if kind == "select":
            raise ValueError("Unknown fake session kind: select")
        return original(kind, context)

    object.__setattr__(runtime.scenario.prompt_pack, "session", without_select)
    with pytest.raises(ValueError, match="select"):
        runtime.orchestrator.run()
    assert runtime.store.events_of_type("EvaluationAttemptStarted") == ()


def test_a_scenario_without_a_select_session_is_rejected_before_the_run_starts(tmp_path: Path, monkeypatch) -> None:
    original = registry_module._fake_scenario
    monkeypatch.setattr(
        registry_module,
        "_fake_scenario",
        lambda **kwargs: dataclasses.replace(original(**kwargs), selection_session=False),
    )
    with pytest.raises(ValueError, match="'fake' has none, so use accepted_pool"):
        build_runtime(_config(tmp_path), run_id="no-select", registry=default_registry())
    assert not (tmp_path / "runs/no-select/events.jsonl").exists()


@pytest.mark.parametrize("value", ["random", 3])
def test_unknown_parent_selection_is_rejected(tmp_path: Path, value) -> None:
    path = _config(tmp_path)
    config = yaml.safe_load(path.read_text())
    config["method"]["settings"] = {"parent_selection": value}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="parent_selection"):
        build_runtime(path, run_id="bad")


def test_an_unknown_rollout_scope_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="rollout_scope"):
        build_runtime(_config(tmp_path, rollout_scope="train"), run_id="bad")
