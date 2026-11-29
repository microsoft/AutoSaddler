"""AutoSaddler as a V3 recipe, in V3's default order: the working harness first, then the training tasks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "regression"))

from scenarios import GOLDEN_DIR, SCENARIOS_BY_NAME, execute  # noqa: E402
from test_v3_matches_v2 import run_v3  # noqa: E402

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
        acceptance=MatchedValidStrictImprovement(),
        development=FullOnAcceptDevelopment(),
        ranking=MeanDevelopmentRanking(),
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
    assert recipe.describe()["parameters"] == {"step_order": "harness_first"}


def test_tasks_first_order_reproduces_v2() -> None:
    recipe = autosaddler_recipe(_policies(), step_order="tasks_first")
    assert [step["role"] for step in recipe.describe()["iteration"]][:2] == ["training_tasks", "working_harness"]


def test_unknown_step_order_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown AutoSaddler step order"):
        autosaddler_recipe(_policies(), step_order="sideways")


def test_parent_selection_does_not_see_the_training_batch(tmp_path: Path) -> None:
    runtime = build_runtime(_config(tmp_path), run_id="harness-first")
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
    assert store.read_json("resolved/recipe.json")["parameters"] == {"step_order": "harness_first"}


def test_tasks_first_parent_selection_sees_the_batch(tmp_path: Path) -> None:
    runtime = build_runtime(_config(tmp_path, step_order="tasks_first"), run_id="tasks-first")
    runtime.orchestrator.run()
    assert _session_context(runtime.store, ":iteration:0:evolve")["train_case_ids"] == ["train-a", "train-b"]


@pytest.mark.parametrize(
    "name",
    ["accept_single", "decline", "two_iterations_with_reflection", "all_pass_early_exit", "empty_mutation"],
)
def test_harness_first_keeps_v2_decisions_in_the_golden_scenarios(name: str, tmp_path: Path) -> None:
    """Reordering changes when the batch is sampled, not what the fake scenarios decide."""
    golden = json.loads((GOLDEN_DIR / f"{name}.json").read_text())
    actual = execute(
        SCENARIOS_BY_NAME[name], "v3", tmp_path / "run", lambda run: run_v3(run, step_order="harness_first")
    )

    def decisions(events):
        kinds = {"BatchSampled", "AcceptanceDecided", "IterationCompleted", "BestCandidateSelected"}
        return [[event["event_type"], event["payload"]] for event in events if event["event_type"] in kinds]

    assert json.loads(json.dumps(decisions(actual["events"]))) == decisions(golden["events"])
    assert json.loads(json.dumps(actual["invocations"])) == golden["invocations"]


@pytest.mark.parametrize(
    ("settings", "message"),
    [({"step_order": "sideways"}, "step_order must be one of"), ({"other": 1}, "extra=\\['other'\\]")],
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
