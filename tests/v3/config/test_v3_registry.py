from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest
import yaml

from autosaddler.v3.config.models import RunConfig
from autosaddler.v3.config import registry as registry_module
from autosaddler.v3.config.registry import PolicyRegistration, build_runtime, default_registry
from autosaddler.v3.plugins.api import (
    SCENARIO_PLUGIN_API_VERSION,
    SCENARIO_PLUGIN_ENTRY_POINT_GROUP,
    ScenarioPlugin,
)


class FixtureDistribution:
    def __init__(self, name: str = "fixture-scenarios", distribution_version: str = "1.2.3") -> None:
        self.metadata = {"Name": name}
        self.version = distribution_version


class FixtureEntryPoint:
    group = SCENARIO_PLUGIN_ENTRY_POINT_GROUP

    def __init__(
        self,
        name: str,
        loaded: object,
        *,
        value: str | None = None,
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self.value = value or f"fixture_plugins:{name}"
        self.dist = FixtureDistribution()
        self._loaded = loaded
        self._error = error

    def load(self) -> object:
        if self._error is not None:
            raise self._error
        return self._loaded


def external_fake_factory(**kwargs: Any):
    return replace(registry_module._fake_scenario(**kwargs), name="external_fake")


def config_value(run_root: Path) -> dict:
    return {
        "schema_version": "autosaddler/v3",
        "method": {"type": "autosaddler"},
        "scenario": {
            "type": "fake",
            "settings": {
                "baseline": {"instruction": "baseline"},
                "target_component": "instruction",
                "improved_text": "improved",
                "train_case_ids": ["train-a", "train-b"],
                "development_case_ids": ["dev-a", "dev-b"],
            },
        },
        "optimization": {
            "task_selection": {"type": "fixed", "batch_size": 2},
            "gate": {"type": "strict_improvement"},
            "development": {"type": "full_on_accept"},
            "final_selection": {"type": "best_on_development"},
            "budget": {"max_rollouts": 100, "max_iterations": 1},
            "diagnosis_patch_timeout_seconds": 10,
        },
        "provider": {
            "type": "fake",
            "capabilities": ["read_workspace", "edit_workspace", "load_skills"],
            "settings": {},
        },
        "storage": {"type": "local", "run_root": str(run_root)},
    }


def write_config(tmp_path: Path, value: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


def test_registry_builds_complete_fake_runtime_and_artifact_layout(tmp_path: Path) -> None:
    runtime = build_runtime(write_config(tmp_path, config_value(tmp_path / "runs")), run_id="registry-run")
    result = runtime.orchestrator.run()
    run_dir = runtime.store.run_dir

    assert result.development_score == 1.0
    for relative in (
        "resolved_config.yaml",
        "resolved/component_graph.json",
        "resolved/scenario_runtime.json",
        "resolved/provider_runtime.json",
        "resolved/policies.json",
        "resolved/sources/harness.json",
        "resolved/sources/dataset.json",
        "resolved/prompts/evolve.md",
        "resolved/prompts/diagnosis_patch.md",
        "resolved/prompts/reflect.md",
        "resolved/schemas/observations.json",
        "resolved/schemas/session_outputs.json",
        "manifest.json",
        "events.jsonl",
        "snapshot.json",
        "evolution_dag.json",
        "strategy/lessons.json",
        "result.json",
    ):
        assert (run_dir / relative).is_file(), relative
    assert list((run_dir / "quarantine/dev").glob("*/evaluation.json"))
    assert list((run_dir / "evaluations").glob("*/evaluation.json"))
    assert list((run_dir / "sessions").glob("*/request.json"))
    assert list((run_dir / "evidence").glob("*/evidence.json"))

    session_text = "\n".join(path.read_text() for path in (run_dir / "sessions").glob("*/request.json"))
    assert "train-a" in session_text
    assert "dev-a" not in session_text and "dev-b" not in session_text


def test_registry_discovers_external_scenario_and_records_runtime_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    plugin = ScenarioPlugin(
        name="external_fake",
        api_version=SCENARIO_PLUGIN_API_VERSION,
        factory=external_fake_factory,
    )
    entry_point = FixtureEntryPoint("external_fake", plugin)
    monkeypatch.setattr(registry_module, "_scenario_entry_points", lambda: (entry_point,))
    registry = default_registry()
    value = config_value(tmp_path / "runs")
    value["scenario"]["type"] = "external_fake"

    runtime = build_runtime(
        write_config(tmp_path, value),
        run_id="external-scenario",
        registry=registry,
    )

    assert "external_fake" in registry.scenarios
    assert runtime.store.read_json("resolved/scenario_runtime.json") == {
        "schema_version": "autosaddler-scenario-runtime/v1",
        "scenario": {"name": "external_fake", "version": "1"},
        "plugin": {
            "api_version": SCENARIO_PLUGIN_API_VERSION,
            "source": "entry_point",
            "entry_point": {
                "group": SCENARIO_PLUGIN_ENTRY_POINT_GROUP,
                "name": "external_fake",
                "value": "fixture_plugins:external_fake",
            },
            "distribution": {"name": "fixture-scenarios", "version": "1.2.3"},
        },
    }


@pytest.mark.parametrize(
    ("entry_point", "error_type", "message"),
    [
        (
            FixtureEntryPoint("broken", object()),
            TypeError,
            "ScenarioPlugin",
        ),
        (
            FixtureEntryPoint(
                "wrong_api",
                ScenarioPlugin(name="wrong_api", api_version="unsupported", factory=external_fake_factory),
            ),
            ValueError,
            "API version",
        ),
        (
            FixtureEntryPoint(
                "entry_point_name",
                ScenarioPlugin(
                    name="descriptor_name",
                    api_version=SCENARIO_PLUGIN_API_VERSION,
                    factory=external_fake_factory,
                ),
            ),
            ValueError,
            "name",
        ),
    ],
)
def test_registry_rejects_invalid_external_scenario_plugins(
    monkeypatch: pytest.MonkeyPatch,
    entry_point: FixtureEntryPoint,
    error_type: type[Exception],
    message: str,
) -> None:
    monkeypatch.setattr(registry_module, "_scenario_entry_points", lambda: (entry_point,))

    with pytest.raises(error_type, match=message):
        default_registry()


def test_registry_rejects_duplicate_and_failed_external_scenario_plugins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    duplicate = ScenarioPlugin(
        name="fake",
        api_version=SCENARIO_PLUGIN_API_VERSION,
        factory=external_fake_factory,
    )
    monkeypatch.setattr(
        registry_module,
        "_scenario_entry_points",
        lambda: (FixtureEntryPoint("fake", duplicate),),
    )
    with pytest.raises(ValueError, match="Duplicate scenario plugin"):
        default_registry()

    monkeypatch.setattr(
        registry_module,
        "_scenario_entry_points",
        lambda: (FixtureEntryPoint("load_failure", object(), error=RuntimeError("boom")),),
    )
    with pytest.raises(RuntimeError, match="load_failure"):
        default_registry()


def test_registry_loads_external_scenario_plugins_deterministically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []

    class RecordingEntryPoint(FixtureEntryPoint):
        def load(self) -> object:
            loaded.append(self.name)
            return super().load()

    entry_points = tuple(
        RecordingEntryPoint(
            name,
            ScenarioPlugin(
                name=name,
                api_version=SCENARIO_PLUGIN_API_VERSION,
                factory=external_fake_factory,
            ),
        )
        for name in ("zeta", "alpha")
    )
    monkeypatch.setattr(registry_module, "_scenario_entry_points", lambda: entry_points)

    default_registry()

    assert loaded == ["alpha", "zeta"]


def test_registry_records_copilot_sdk_version_in_resolved_provenance_and_manifest(tmp_path: Path) -> None:
    value = config_value(tmp_path / "runs")
    value["provider"] = {
        "type": "copilot",
        "capabilities": ["read_workspace", "edit_workspace", "load_skills"],
        "settings": {"model": "test-model", "reasoning_effort": None},
    }

    runtime = build_runtime(write_config(tmp_path, value), run_id="copilot-runtime")

    expected = {
        "schema_version": "autosaddler-provider-runtime/v1",
        "provider_type": "copilot",
        "sdk": {
            "distribution": "github-copilot-sdk",
            "version": version("github-copilot-sdk"),
        },
    }
    resolved = json.loads((runtime.store.run_dir / "resolved/provider_runtime.json").read_text())
    manifest_path = runtime.store.run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert resolved == expected
    assert manifest["provider_runtime"] == expected
    runtime.store.validate_integrity()

    manifest["provider_runtime"]["sdk"]["version"] = "different"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="provider_runtime differs"):
        runtime.store.validate_integrity()


@pytest.mark.parametrize("split", ["train_case_ids", "development_case_ids"])
def test_registry_rejects_duplicate_case_ids_before_any_session(tmp_path: Path, split: str) -> None:
    value = config_value(tmp_path / "runs")
    ids = value["scenario"]["settings"][split]
    value["scenario"]["settings"][split] = [ids[0], ids[0]]

    with pytest.raises(ValueError, match="unique within the train and development splits"):
        build_runtime(write_config(tmp_path, value), run_id="duplicates")

    assert not list((tmp_path / "runs").glob("*/sessions/*"))
    assert not list((tmp_path / "runs").glob("*/audit/fake_paid_work.jsonl"))


def test_registry_rejects_unknown_names_and_extra_keys(tmp_path: Path) -> None:
    unknown = config_value(tmp_path / "runs")
    unknown["provider"]["type"] = "mystery"
    with pytest.raises(ValueError, match="providers.mystery"):
        build_runtime(write_config(tmp_path, unknown), run_id="unknown")

    extra = config_value(tmp_path / "runs")
    extra["optimization"]["gate"]["threshold"] = 0.1
    with pytest.raises(ValueError, match=r"extra=\['threshold'\]"):
        build_runtime(write_config(tmp_path, extra), run_id="extra")

    gate_settings = config_value(tmp_path / "runs")
    gate_settings["optimization"]["gate"]["settings"] = {"threshold": 0.1}
    with pytest.raises(ValueError, match=r"gate.settings for strict_improvement: \['threshold'\]"):
        build_runtime(write_config(tmp_path, gate_settings), run_id="gate-settings")


@pytest.mark.parametrize(
    ("old_key", "old_value", "hint"),
    [
        ("acceptance", {"type": "matched_valid_strict_improvement"}, "gate {type: strict_improvement}"),
        ("ranking", {"type": "mean_development_score_earliest"}, "settings: {tie_break: earliest}"),
    ],
)
def test_renamed_optimization_keys_name_their_replacement(tmp_path: Path, old_key, old_value, hint) -> None:
    value = config_value(tmp_path / "runs")
    value["optimization"][old_key] = old_value
    with pytest.raises(ValueError, match=re.escape(hint)):
        RunConfig.load(write_config(tmp_path, value))


def test_final_selection_settings_choose_the_tie_break(tmp_path: Path) -> None:
    value = config_value(tmp_path / "runs")
    value["optimization"]["final_selection"]["settings"] = {"tie_break": "earliest"}
    runtime = build_runtime(write_config(tmp_path, value), run_id="earliest")
    assert runtime.policies.final_selection.tie_break == "earliest"
    policies = runtime.store.read_json("resolved/policies.json")
    assert policies["final_selection"] == {"type": "best_on_development", "settings": {"tie_break": "earliest"}}
    assert policies["objective"] == {"type": "score"} and policies["gate"] == {"type": "strict_improvement"}
    value["optimization"]["final_selection"]["settings"] = {"tie_break": "random"}
    with pytest.raises(ValueError, match="tie_break must be"):
        build_runtime(write_config(tmp_path, value), run_id="random")


def test_gate_and_final_selection_must_support_the_objective_and_the_method(tmp_path: Path) -> None:
    registry = default_registry()
    registry.objectives["toy_objective"] = lambda settings: object()
    registry.gates["toy_gate"] = PolicyRegistration(lambda settings, objective: object(), frozenset({"toy_objective"}))
    value = config_value(tmp_path / "runs")
    value["optimization"]["objective"] = {"type": "toy_objective"}
    with pytest.raises(ValueError, match="gate 'strict_improvement' does not support objective 'toy_objective'"):
        build_runtime(write_config(tmp_path, value), run_id="objective", registry=registry)
    value = config_value(tmp_path / "runs")
    value["optimization"]["objective"] = {"type": "toy_objective"}
    value["optimization"]["gate"] = {"type": "toy_gate"}
    registry.final_selections["toy_final"] = PolicyRegistration(
        lambda settings, objective: object(), frozenset({"toy_objective"})
    )
    value["optimization"]["final_selection"] = {"type": "toy_final"}
    with pytest.raises(ValueError, match="method 'autosaddler' does not accept gate 'toy_gate'"):
        build_runtime(write_config(tmp_path, value), run_id="method", registry=registry)
    assert not (tmp_path / "runs/objective").exists() and not (tmp_path / "runs/method").exists()


def test_config_rejects_removed_generic_session_timeout_key(tmp_path: Path) -> None:
    removed_only = config_value(tmp_path / "runs")
    removed_only["optimization"].pop("diagnosis_patch_timeout_seconds")
    removed_only["optimization"]["session_timeout_seconds"] = 10
    with pytest.raises(ValueError, match="diagnosis_patch_timeout_seconds"):
        RunConfig.load(write_config(tmp_path, removed_only))

    conflicting = config_value(tmp_path / "runs")
    conflicting["optimization"]["session_timeout_seconds"] = 10
    with pytest.raises(ValueError, match="session_timeout_seconds"):
        RunConfig.load(write_config(tmp_path, conflicting))


@pytest.mark.parametrize(
    "key",
    [
        "diagnosis_patch_timeout_seconds",
        "selection_timeout_seconds",
        "reflection_timeout_seconds",
        "session_retry_backoff_seconds",
    ],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_config_rejects_timeouts_that_are_not_finite(tmp_path: Path, key: str, value: float) -> None:
    config = config_value(tmp_path / "runs")
    config["optimization"][key] = value  # written as YAML's .nan and .inf
    with pytest.raises(ValueError, match=f"{key} must be (positive|nonnegative) and finite"):
        RunConfig.load(write_config(tmp_path, config))


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"retry_backoff_seconds": math.inf}, "retry backoff must be nonnegative and finite"),
        ({"retry_backoff_seconds": -1.0}, "retry backoff must be nonnegative and finite"),
        ({"timeouts": {"evolve": math.nan}}, "timeouts must be positive and finite: \\['evolve'\\]"),
        ({"timeouts": {"reflect": 0.0}}, "timeouts must be positive and finite: \\['reflect'\\]"),
    ],
)
def test_a_session_runner_built_directly_rejects_timeouts_that_are_not_finite(
    tmp_path: Path, options: dict, error: str
) -> None:
    from autosaddler.v3.foundation.sessions import SessionRunner
    from autosaddler.v3.storage.local import LocalRunStore

    arguments = {
        "store": LocalRunStore(run_dir=tmp_path / "run", run_id="run"),
        "provider": None,
        "harness_space": None,
        "run_invocation_id": "invocation",
        "timeouts": {"evolve": 60.0},
        **options,
    }
    with pytest.raises(ValueError, match=error):
        SessionRunner(**arguments)


def test_copilot_tools_setting_defaults_to_base_and_accepts_extended() -> None:
    from autosaddler.v3.config.registry import _copilot_provider
    from autosaddler.v3.providers.workspace_renderer import (
        COPILOT_CAPABILITY_TO_TOOLS,
        COPILOT_EXTENDED_CAPABILITY_TO_TOOLS,
    )

    settings = {"model": "gpt-5.5", "reasoning_effort": "xhigh"}
    base = _copilot_provider(settings)
    assert base._transport.config.tools == "base"
    assert dict(base._renderer.capability_tools) == dict(COPILOT_CAPABILITY_TO_TOOLS)
    extended = _copilot_provider({**settings, "tools": "extended"})
    assert extended._transport.config.tools == "extended"
    assert dict(extended._renderer.capability_tools) == dict(COPILOT_EXTENDED_CAPABILITY_TO_TOOLS)
    with pytest.raises(ValueError, match="'base' or 'extended'"):
        _copilot_provider({**settings, "tools": "all"})
