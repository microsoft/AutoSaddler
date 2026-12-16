"""Configuration-time checks of the recipe extension points: scenario features and recorded session kinds."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import yaml

from autosaddler.v3.config.registry import build_runtime, default_registry
from autosaddler.v3.methods.autosaddler import autosaddler_recipe

REPO_ROOT = Path(__file__).resolve().parents[3]


def _config(tmp_path: Path, method: str) -> Path:
    value = yaml.safe_load((REPO_ROOT / "configs/v3/local_template.yaml").read_text())
    value["method"] = {"type": method, "settings": {}}
    value["storage"]["run_root"] = str(tmp_path / "runs")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


def _registry_with(recipe_change: dict):
    registry = default_registry()
    autosaddler = registry.methods["autosaddler"]

    def toy(policies, settings, session_timeouts):
        return dataclasses.replace(
            autosaddler.factory(policies, settings, session_timeouts), method="toy", **recipe_change
        )

    registry.methods["toy"] = dataclasses.replace(autosaddler, factory=toy)
    return registry


def test_a_recipe_needing_a_scenario_feature_is_rejected_before_the_run_starts(tmp_path: Path) -> None:
    registry = _registry_with({"scenario_features": frozenset({"task_agent_usage"})})
    with pytest.raises(ValueError, match="needs scenario features \\['task_agent_usage'\\]"):
        build_runtime(_config(tmp_path, "toy"), run_id="toy", registry=registry)
    assert not (tmp_path / "runs/toy/events.jsonl").exists()


def test_recorded_session_kinds_follow_the_recipe(tmp_path: Path) -> None:
    registry = _registry_with(
        {"session_timeouts": {"prepare": 5.0}, "session_kinds": ("prepare", "diagnose_patch", "reflect")}
    )
    runtime = build_runtime(_config(tmp_path, "toy"), run_id="toy", registry=registry)
    kinds = runtime.store.read_json("resolved/schemas/session_outputs.json")["kinds"]
    assert kinds == ["prepare", "diagnose_patch", "reflect"]


def test_default_recorded_session_kinds_list_the_recipe_kinds_last(tmp_path: Path) -> None:
    registry = _registry_with({"session_timeouts": {"extract": 5.0}})
    runtime = build_runtime(_config(tmp_path, "toy"), run_id="toy", registry=registry)
    kinds = runtime.store.read_json("resolved/schemas/session_outputs.json")["kinds"]
    assert kinds == ["evolve", "diagnose_patch", "reflect", "extract"]


def test_the_autosaddler_recipe_uses_no_extension_point() -> None:
    from autosaddler.v3.core.policies import (
        BudgetPolicy,
        FixedTaskSelectionPolicy,
        FullOnAcceptDevelopment,
        MatchedValidStrictImprovement,
        MeanDevelopmentRanking,
        PolicyBundle,
    )

    recipe = autosaddler_recipe(
        PolicyBundle(
            task_selection=FixedTaskSelectionPolicy(batch_size=1),
            gate=MatchedValidStrictImprovement(),
            development=FullOnAcceptDevelopment(),
            final_selection=MeanDevelopmentRanking(),
            budget=BudgetPolicy(max_rollouts=1, max_iterations=1),
        )
    )
    assert not recipe.session_timeouts and not recipe.session_kinds and recipe.prompt_overlay is None
    assert not recipe.resolved_entities and not recipe.scenario_features
    assert set(recipe.describe()) == {"schema_version", "method", "start", "iteration", "state", "final", "parameters"}
