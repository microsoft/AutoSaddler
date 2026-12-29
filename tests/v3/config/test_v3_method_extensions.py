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


def test_a_scenario_variant_for_the_method_is_used_and_recorded(tmp_path: Path) -> None:
    """A recipe with method_support gets the scenario's variant; the run records the variant's provenance."""
    registry = _registry_with({"method_support": "toy-support"})
    fake = registry.scenarios["fake"]
    calls = []

    def with_variant(**kwargs):
        components = fake(**kwargs)

        def variant(method, support):
            calls.append((method, support))
            return dataclasses.replace(
                components, resolved_entities={**components.resolved_entities, "resolved/toy_variant.json": "toy\n"}
            )

        return dataclasses.replace(components, method_variant=variant)

    registry.scenarios["fake"] = with_variant
    runtime = build_runtime(_config(tmp_path, "toy"), run_id="toy", registry=registry)

    assert calls == [("toy", "toy-support")]
    assert runtime.scenario.method == "toy" and runtime.orchestrator.scenario is runtime.scenario
    assert (runtime.store.run_dir / "resolved/toy_variant.json").read_text() == "toy\n"

    # Without method_support the variant is not asked for, and nothing is recorded for it.
    registry.methods["toy"] = dataclasses.replace(
        registry.methods["toy"],
        factory=lambda policies, settings, timeouts: dataclasses.replace(
            registry.methods["autosaddler"].factory(policies, settings, timeouts), method="toy"
        ),
    )
    (tmp_path / "plain").mkdir()
    plain = build_runtime(_config(tmp_path / "plain", "toy"), run_id="toy", registry=registry)
    assert calls == [("toy", "toy-support")]
    assert plain.scenario.method is None
    assert not (plain.store.run_dir / "resolved/toy_variant.json").exists()


# --- the order of the configuration-time checks, and what the run records ------------------------------------------


def _counting_scenarios(registry, change=None):
    """The fake scenario factory, counting its calls; ``change`` adapts the components it returns."""
    fake = registry.scenarios["fake"]
    calls: list[str] = []

    def factory(**kwargs):
        calls.append("scenario")
        components = fake(**kwargs)
        return change(components) if change is not None else components

    registry.scenarios["fake"] = factory
    return calls


def test_an_invalid_recipe_is_rejected_before_the_scenario_or_the_run_directory_exist(tmp_path: Path) -> None:
    from autosaddler.v3.orchestrator import RecipeError

    registry = _registry_with({"session_timeouts": {"reflect": 5.0}})
    calls = _counting_scenarios(registry)
    with pytest.raises(RecipeError, match="redefines base session kinds"):
        build_runtime(_config(tmp_path, "toy"), run_id="toy", registry=registry)
    assert calls == []
    assert not (tmp_path / "runs/toy").exists()


def test_a_recipe_cannot_need_an_unknown_scenario_feature(tmp_path: Path) -> None:
    from autosaddler.v3.orchestrator import RecipeError

    # ``harness_space`` is a field of the components but not a feature (getattr would find it truthy).
    registry = _registry_with({"scenario_features": frozenset({"harness_space"})})
    with pytest.raises(RecipeError, match="unknown scenario features \\['harness_space'\\]"):
        build_runtime(_config(tmp_path, "toy"), run_id="toy", registry=registry)


def test_the_scenario_variant_for_the_method_can_supply_a_feature_the_method_needs(tmp_path: Path) -> None:
    registry = _registry_with({"scenario_features": frozenset({"task_agent_usage"}), "method_support": "support"})

    def with_variant(components):
        assert not components.task_agent_usage
        return dataclasses.replace(
            components,
            method_variant=lambda method, support: dataclasses.replace(components, task_agent_usage=True),
        )

    _counting_scenarios(registry, with_variant)
    runtime = build_runtime(_config(tmp_path, "toy"), run_id="toy", registry=registry)
    assert runtime.scenario.method == "toy" and runtime.scenario.task_agent_usage


def test_the_provider_must_have_the_capabilities_the_scenario_variant_needs(tmp_path: Path) -> None:
    registry = _registry_with({"method_support": "support"})

    def with_variant(components):
        needs = components.required_capabilities | {"not_provided"}
        return dataclasses.replace(
            components,
            method_variant=lambda method, support: dataclasses.replace(components, required_capabilities=needs),
        )

    _counting_scenarios(registry, with_variant)
    with pytest.raises(ValueError, match="lacks required capabilities: \\['not_provided'\\]"):
        build_runtime(_config(tmp_path, "toy"), run_id="toy", registry=registry)


def test_a_variant_that_declines_the_method_is_asked_once(tmp_path: Path) -> None:
    registry = _registry_with({"method_support": "support"})
    asked: list[str] = []

    def with_variant(components):
        return dataclasses.replace(components, method_variant=lambda method, support: asked.append(method))

    _counting_scenarios(registry, with_variant)
    runtime = build_runtime(_config(tmp_path, "toy"), run_id="toy", registry=registry)
    assert asked == ["toy"]
    assert runtime.scenario.method is None and runtime.scenario.method_variant is None


@dataclasses.dataclass
class _Overlay:
    name: str = "toy_overlay"

    def wrap(self, prompt_pack, store):
        return ("wrapped", prompt_pack)


def test_the_runtime_scenario_is_the_one_the_orchestrator_runs(tmp_path: Path) -> None:
    registry = _registry_with({"prompt_overlay": _Overlay()})
    runtime = build_runtime(_config(tmp_path, "toy"), run_id="toy", registry=registry)
    assert runtime.scenario is runtime.orchestrator.scenario
    assert runtime.scenario.prompt_pack[0] == "wrapped"
    assert runtime.orchestrator.services.scenario is runtime.scenario


def test_recipe_provenance_is_recorded_and_cannot_replace_the_common_records(tmp_path: Path) -> None:
    registry = _registry_with({"resolved_entities": {"resolved/toy/method.json": {"prompts": ["toy.md"]}}})
    runtime = build_runtime(_config(tmp_path, "toy"), run_id="toy", registry=registry)
    assert runtime.store.read_json("resolved/toy/method.json") == {"prompts": ["toy.md"]}

    registry = _registry_with({"resolved_entities": {"resolved/policies.json": {"forged": True}}})
    (tmp_path / "collision").mkdir()
    with pytest.raises(ValueError, match="Recipe resolved entities collide with common entities"):
        build_runtime(_config(tmp_path / "collision", "toy"), run_id="toy", registry=registry)


def test_recipe_session_kinds_get_their_timeouts(tmp_path: Path) -> None:
    registry = _registry_with({"session_timeouts": {"extract": 7.0}})
    runtime = build_runtime(_config(tmp_path, "toy"), run_id="toy", registry=registry)
    timeouts = runtime.orchestrator.services.sessions.timeouts
    assert timeouts["extract"] == 7.0 and timeouts["diagnose_patch"] == runtime.config.optimization.diagnosis_patch_timeout_seconds
