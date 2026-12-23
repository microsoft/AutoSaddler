"""Shared components accept hooks that add a method's context; they may add keys but not replace the component's."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from autosaddler.v3.components.shared import AgentParentSelection, FailureDrivenPatch, Reflection
from autosaddler.v3.core.policies import (
    BudgetPolicy,
    EpochShuffledTaskSelectionPolicy,
    FullOnAcceptDevelopment,
    MatchedValidStrictImprovement,
    MeanDevelopmentRanking,
    PolicyBundle,
)
from autosaddler.v3.methods.autosaddler import autosaddler_recipe
from autosaddler.v3.orchestrator import Orchestrator
from autosaddler.v3.plugins.fake import FakeScenarioSettings, build_fake_components
from autosaddler.v3.providers.fake import FakeAgentProvider, PaidWorkLedger
from autosaddler.v3.storage.local import LocalRunStore, _projection_name

TIMEOUTS = {"evolve": 5.0, "diagnose_patch": 5.0, "reflect": 5.0}


def _run(tmp_path: Path, **components):
    run_dir = tmp_path / "run"
    store = LocalRunStore(run_dir=run_dir, run_id="hooks")
    store.initialize(resolved_config={"schema_version": "autosaddler/v3"}, resolved_entities={})
    ledger = PaidWorkLedger(run_dir / "audit/fake_paid_work.jsonl")
    scenario = build_fake_components(
        settings=FakeScenarioSettings(
            baseline={"instruction": "baseline"},
            target_component="instruction",
            improved_text="improved",
            train_case_ids=("train-a", "train-b"),
            development_case_ids=("dev-a",),
        ),
        run_dir=run_dir,
        store=store,
        ledger=ledger,
    )
    policies = PolicyBundle(
        task_selection=EpochShuffledTaskSelectionPolicy(batch_size=2, seed=0),
        gate=MatchedValidStrictImprovement(),
        development=FullOnAcceptDevelopment(),
        final_selection=MeanDevelopmentRanking(),
        budget=BudgetPolicy(max_rollouts=100, max_iterations=1),
    )
    recipe = autosaddler_recipe(policies)
    parent, batch, run, patch, *rest = recipe.iteration
    recipe = dataclasses.replace(
        recipe,
        iteration=(components.get("parent", parent), batch, run, components.get("patch", patch), *rest),
        state=(recipe.state[0], components.get("reflection", recipe.state[1])),
    )
    Orchestrator(
        store=store,
        scenario=scenario,
        provider=FakeAgentProvider(ledger),
        recipe=recipe,
        budget=policies.budget,
        session_timeouts=TIMEOUTS,
    ).run()
    return store


def _context(store, suffix: str) -> dict:
    started = next(
        event
        for event in store.events_of_type("SessionStarted")
        if str(event.payload["logical_operation_id"]).endswith(suffix)
    )
    request = store.read_json(started.payload["request"]["uri"])
    return json.loads(request["spec"]["workspace_files"]["session_context.json"])


def test_hooks_add_context_to_each_session_and_act_on_lessons(tmp_path: Path) -> None:
    seen: list[tuple[str, int]] = []
    store = _run(
        tmp_path,
        parent=AgentParentSelection(extra_context=lambda iteration, services: {"note": f"evolve-{iteration.number}"}),
        patch=FailureDrivenPatch(extra_context=lambda iteration, services: {"note": "diagnose"}),
        reflection=Reflection(
            obligation_context=lambda iteration, services: {"method_feedback": {"iteration": iteration.number}},
            extra_context=lambda obligation, services: {"note": obligation["method_feedback"]},
            after_lessons=lambda obligation_id, obligation, lessons, services: seen.append(
                (obligation_id, len(lessons))
            ),
        ),
    )

    assert _context(store, ":iteration:0:evolve")["note"] == "evolve-0"
    assert _context(store, ":iteration:0:diagnose-patch")["note"] == "diagnose"
    assert _context(store, ":reflect")["note"] == {"iteration": 0}
    scheduled = store.events_of_type("DeferredWorkScheduled")[0]
    assert scheduled.payload["method_feedback"] == {"iteration": 0}
    assert seen == [(scheduled.payload["obligation_id"], 1)]


def test_hooks_cannot_replace_the_component_context(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="overrides context keys: \\['candidate_ids'\\]"):
        _run(tmp_path, parent=AgentParentSelection(extra_context=lambda iteration, services: {"candidate_ids": []}))


@pytest.mark.parametrize("namespace", ["autosaddler.", "../escape", ".hidden", "..\\escape", "a\\b", "a/b"])
def test_extension_projections_reject_unsafe_namespaces(namespace: str) -> None:
    with pytest.raises(ValueError, match="Unsafe extension namespace"):
        _projection_name(namespace)


def _plain_store(tmp_path: Path) -> LocalRunStore:
    store = LocalRunStore(run_dir=tmp_path / "run", run_id="namespaces")
    store.initialize(resolved_config={"schema_version": "autosaddler/v3"}, resolved_entities={})
    return store


def test_each_extension_namespace_gets_its_own_projection(tmp_path: Path) -> None:
    store = _plain_store(tmp_path)
    store.append("ExtensionStateChanged", "op-1", {"namespace": "autosaddler.curriculum", "arm": "a"})
    store.append("ExtensionStateChanged", "op-2", {"namespace": "my_method", "step": 1})
    store.append("ExtensionStateChanged", "op-3", {"namespace": "autosaddler.curriculum", "arm": "b"})

    curriculum = json.loads((store.run_dir / "strategy/curriculum.json").read_text())
    assert curriculum["namespace"] == "autosaddler.curriculum"
    assert [change["arm"] for change in curriculum["changes"]] == ["a", "b"]
    assert json.loads((store.run_dir / "strategy/my_method.json").read_text())["changes"] == [
        {"namespace": "my_method", "step": 1}
    ]
    assert json.loads((store.run_dir / "strategy/lessons.json").read_text())["changes"] == []


@pytest.mark.parametrize(
    ("recorded", "namespace", "error"),
    [
        ((), "..\\escape", "Unsafe extension namespace"),
        ((), "autosaddler.", "Unsafe extension namespace"),
        ((), None, "string namespace"),
        # The store's own lessons projection, and two namespaces that project to the same file.
        ((), "lessons", "collides with autosaddler.lessons"),
        (("autosaddler.curriculum",), "curriculum", "collides with autosaddler.curriculum"),
        (("curriculum",), "autosaddler.curriculum", "collides with curriculum"),
    ],
)
def test_an_unusable_extension_namespace_is_rejected_before_it_is_recorded(
    tmp_path: Path, recorded: tuple[str, ...], namespace: str | None, error: str
) -> None:
    store = _plain_store(tmp_path)
    for index, other in enumerate(recorded):
        store.append("ExtensionStateChanged", f"recorded-{index}", {"namespace": other})
    before = store.events()

    with pytest.raises((TypeError, ValueError), match=error):
        store.append("ExtensionStateChanged", "bad", {"namespace": namespace, "value": 1})

    # Nothing was recorded, and the run can go on.
    assert store.events() == before
    store.append("ExtensionStateChanged", "lesson", {"namespace": "autosaddler.lessons", "lessons": []})
    assert len(json.loads((store.run_dir / "strategy/lessons.json").read_text())["changes"]) == 1
    assert not list((store.run_dir).rglob("escape*"))


def test_extension_projections_are_named_after_the_namespace() -> None:
    assert _projection_name("autosaddler.curriculum") == "curriculum"
    assert _projection_name("my_method") == "my_method"


def test_opt_in_component_flags_default_off() -> None:
    from autosaddler.v3.components.shared import FailureDrivenPatch, MinibatchRun

    assert MinibatchRun().early_exit and MinibatchRun().name == "minibatch_run"
    without = MinibatchRun(early_exit=False)
    assert not without.early_exit and without.name == "minibatch_run_without_early_exit"
    assert not FailureDrivenPatch().keep_recorded_candidate
    assert FailureDrivenPatch(keep_recorded_candidate=True).keep_recorded_candidate
