"""AutoSaddler as a V3 recipe: the working harness first, then the training tasks."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "regression"))

from scenarios import GOLDEN_DIR, SCENARIOS_BY_NAME, execute  # noqa: E402
from test_v3_matches_v2 import run_v3, v2_order_recipe  # noqa: E402

from autosaddler.v3.cli import main  # noqa: E402
from autosaddler.v3.config.registry import build_runtime  # noqa: E402
from autosaddler.v3.core.policies import (  # noqa: E402
    BudgetPolicy,
    FixedTaskSelectionPolicy,
    FullOnAcceptDevelopment,
    MatchedValidStrictImprovement,
    MeanDevelopmentRanking,
    PolicyBundle,
)
from autosaddler.v3.methods.autosaddler import autosaddler_recipe  # noqa: E402

V3_ROOT = Path(__file__).parents[3] / "src/autosaddler/v3"
REPO_ROOT = Path(__file__).parents[3]


def _policies() -> PolicyBundle:
    return PolicyBundle(
        task_selection=FixedTaskSelectionPolicy(batch_size=2),
        gate=MatchedValidStrictImprovement(),
        development=FullOnAcceptDevelopment(),
        final_selection=MeanDevelopmentRanking(),
        budget=BudgetPolicy(max_rollouts=100, max_iterations=1),
    )


def _config(tmp_path: Path, **method_settings) -> Path:
    value = yaml.safe_load((REPO_ROOT / "configs/v3/local_template.yaml").read_text())
    value["method"]["settings"] = method_settings
    value["storage"]["run_root"] = str(tmp_path / "runs")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


def _session_context(store, logical_suffix: str) -> dict:
    started = next(
        event
        for event in store.events_of_type("SessionStarted")
        if str(event.payload["logical_operation_id"]).endswith(logical_suffix)
    )
    request = store.read_json(started.payload["request"]["uri"])
    return json.loads(request["spec"]["workspace_files"]["session_context.json"])


def test_default_recipe_chooses_the_harness_before_the_tasks() -> None:
    recipe = autosaddler_recipe(_policies())
    assert [step["role"] for step in recipe.describe()["iteration"]] == [
        "working_harness",
        "training_tasks",
        "evidence",
        "harness_update",
        "gate",
        "development",
    ]
    assert recipe.describe()["parameters"] == {}


def test_parent_selection_does_not_see_the_training_batch(tmp_path: Path) -> None:
    runtime = build_runtime(_config(tmp_path), run_id="recipe")
    runtime.orchestrator.run()
    store = runtime.store

    evolve_context = _session_context(store, ":iteration:0:evolve")
    diagnosis_context = _session_context(store, ":iteration:0:diagnose-patch")
    assert "train_case_ids" not in evolve_context
    assert diagnosis_context["train_case_ids"] == ["train-a", "train-b"]

    events = store.events()
    evolve_started = next(i for i, e in enumerate(events) if e.event_type == "SessionStarted")
    batch_sampled = next(i for i, e in enumerate(events) if e.event_type == "BatchSampled")
    assert evolve_started < batch_sampled
    assert store.read_json("resolved/recipe.json")["iteration"][:2] == [
        {"component": "agent_parent_selection", "role": "working_harness"},
        {"component": "fixed_batch", "role": "training_tasks"},
    ]


@pytest.mark.parametrize(
    "name",
    ["accept_single", "decline", "two_iterations_with_reflection", "all_pass_early_exit", "empty_mutation"],
)
def test_v3_order_keeps_v2_decisions_in_the_golden_scenarios(name: str, tmp_path: Path) -> None:
    """Choosing the harness first changes when the batch is sampled, not what the fake scenarios decide."""
    golden = json.loads((GOLDEN_DIR / f"{name}.json").read_text())
    actual = execute(
        SCENARIOS_BY_NAME[name], "v3", tmp_path / "run", lambda run: run_v3(run, recipe_factory=autosaddler_recipe)
    )

    def decisions(events):
        kinds = {"BatchSampled", "AcceptanceDecided", "IterationCompleted", "BestCandidateSelected"}
        return [[event["event_type"], event["payload"]] for event in events if event["event_type"] in kinds]

    assert json.loads(json.dumps(decisions(actual["events"]))) == decisions(golden["events"])
    assert json.loads(json.dumps(actual["invocations"])) == golden["invocations"]


@pytest.mark.parametrize("recipe_factory", [autosaddler_recipe, v2_order_recipe])
def test_resume_after_a_recorded_rejection_keeps_it(recipe_factory, tmp_path: Path) -> None:
    """A crash right after MutationRejected must not ask the exhausted diagnosis session again (a V2 bug)."""
    spec = SCENARIOS_BY_NAME["diagnosis_retries_exhausted"]

    def optimize(run):
        return run_v3(run, recipe_factory=recipe_factory)

    def rejections(events):
        return [event["payload"] for event in events if event["event_type"] == "MutationRejected"]

    uninterrupted = execute(spec, "v3", tmp_path / "uninterrupted", optimize)
    crash_point = next(e["sequence"] for e in uninterrupted["events"] if e["event_type"] == "MutationRejected")
    resumed = execute(
        dataclasses.replace(spec, interrupt_after_transition=crash_point), "v3", tmp_path / "resumed", optimize
    )

    assert [invocation["status"] for invocation in resumed["invocations"]] == ["raised", "completed"]
    assert rejections(resumed["events"]) == rejections(uninterrupted["events"])


@pytest.mark.parametrize(
    ("settings", "message"),
    [({"step_order": "tasks_first"}, "extra=\\['step_order'\\]"), ({"other": 1}, "extra=\\['other'\\]")],
)
def test_invalid_method_settings_are_rejected(tmp_path: Path, settings, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_runtime(_config(tmp_path, **settings), run_id="bad")


def test_unknown_method_is_rejected(tmp_path: Path) -> None:
    path = _config(tmp_path)
    value = yaml.safe_load(path.read_text())
    value["method"] = {"type": "nosuchsaddler"}
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="Unknown registry name methods.nosuchsaddler"):
        build_runtime(path, run_id="bad")


def test_config_requires_a_method_section(tmp_path: Path) -> None:
    path = _config(tmp_path)
    value = yaml.safe_load(path.read_text())
    del value["method"]
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="missing=\\['method'\\]"):
        build_runtime(path, run_id="bad")


def test_cli_runs_the_configured_method(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["autosaddler-v3", "--config", str(_config(tmp_path)), "--run-id", "cli-run"])
    main()
    output = capsys.readouterr().out
    assert "method=autosaddler" in output
    assert "development_score=1.000000" in output


def test_v3_selection_prompts_do_not_refer_to_the_training_batch() -> None:
    evolve_method = (V3_ROOT / "prompting/methodology/prompts/evolve-method.md").read_text()
    meta_are_evolve = (V3_ROOT / "plugins/meta_are/prompts/evolve.md").read_text()
    history_skill = (V3_ROOT / "prompting/methodology/skills/history-analysis/SKILL.md").read_text()
    assert "training batch" not in evolve_method
    assert "training case IDs" not in meta_are_evolve
    assert "When the session has a training batch" in history_skill


def test_v3_does_not_import_v2() -> None:
    offenders = [
        str(path.relative_to(V3_ROOT))
        for path in V3_ROOT.rglob("*.py")
        if "autosaddler.v2" in path.read_text() or "autosaddler.v1" in path.read_text()
    ]
    assert offenders == []
