"""The optional full-coverage capability-to-steering transition, ported from the ActiveSaddler research branch."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest
from test_v3_config import _settings_mapping
from test_v3_prompt_pack import _store


def test_settings_without_transition_keys_keep_iteration_schedule(tmp_path: Path) -> None:
    from autosaddler.v3.plugins.meta_are.config import MetaARESettings

    mapping, _ = _settings_mapping(tmp_path)
    settings = MetaARESettings.from_mapping(mapping, base_dir=tmp_path)

    assert settings.capability_transition_mode is None
    assert settings.capability_phase_max_iterations == 0


def test_settings_accept_full_coverage_transition(tmp_path: Path) -> None:
    from autosaddler.v3.plugins.meta_are.config import MetaARESettings

    mapping, _ = _settings_mapping(tmp_path)
    legacy = MetaARESettings.from_mapping(mapping, base_dir=tmp_path)
    mapping.update(
        {
            "capability_phase_iterations": 0,
            "capability_transition_mode": "full_coverage",
            "capability_phase_max_iterations": 30,
        }
    )
    settings = MetaARESettings.from_mapping(mapping, base_dir=tmp_path)

    assert settings.capability_transition_mode == "full_coverage"
    assert settings.capability_phase_max_iterations == 30
    assert settings.execution_fingerprint != legacy.execution_fingerprint


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"capability_transition_mode": "full_coverage"}, "both or neither"),
        (
            {"capability_transition_mode": "epochs", "capability_phase_max_iterations": 0},
            "capability_transition_mode",
        ),
        (
            {"capability_transition_mode": "iterations", "capability_phase_max_iterations": 5},
            "applies only to full_coverage",
        ),
        (
            {"capability_transition_mode": "full_coverage", "capability_phase_max_iterations": 0},
            "must be 0 for full_coverage",
        ),
    ],
)
def test_settings_reject_inconsistent_capability_transitions(tmp_path: Path, overrides: dict, error: str) -> None:
    from autosaddler.v3.plugins.meta_are.config import MetaARESettings

    mapping, _ = _settings_mapping(tmp_path)
    mapping.update(overrides)
    with pytest.raises(ValueError, match=error):
        MetaARESettings.from_mapping(mapping, base_dir=tmp_path)


def _pack(tmp_path: Path, **options):
    from autosaddler.v3.plugins.meta_are.prompt_pack import MetaAREPromptPack

    store = _store(tmp_path)
    pack = MetaAREPromptPack(
        store=store,
        writable_paths=(PurePosixPath("are/simulation/agents/default_agent"),),
        capability_phase_iterations=0,
        capability_transition_mode="full_coverage",
        train_case_ids=("a", "b", "c"),
        **options,
    )
    return store, pack


def _sample(store, iteration: int, *case_ids: str) -> None:
    store.append(
        "BatchSampled",
        f"run:iteration:{iteration}:batch",
        {"iteration": iteration, "case_ids": list(case_ids), "provenance": {}},
    )


def test_full_coverage_switches_after_every_training_case_was_sampled_in_an_earlier_iteration(tmp_path: Path) -> None:
    store, pack = _pack(tmp_path)

    _sample(store, 0, "a", "b")
    assert pack.patch_phase(1) == "capability"
    _sample(store, 1, "c", "a")
    # The batch of the iteration itself does not count.
    assert pack.patch_phase(1) == "capability"
    assert pack.patch_phase(2) == "steering"


def test_full_coverage_switches_at_the_iteration_cap(tmp_path: Path) -> None:
    store, pack = _pack(tmp_path, capability_phase_max_iterations=2)

    _sample(store, 0, "a")
    assert pack.patch_phase(1) == "capability"
    assert pack.patch_phase(2) == "steering"


def test_full_coverage_requires_training_case_ids(tmp_path: Path) -> None:
    from autosaddler.v3.plugins.meta_are.prompt_pack import MetaAREPromptPack

    with pytest.raises(ValueError, match="require training case IDs"):
        MetaAREPromptPack(
            store=_store(tmp_path),
            writable_paths=(PurePosixPath("hook.json"),),
            capability_phase_iterations=0,
            capability_transition_mode="full_coverage",
        )


@pytest.mark.parametrize("max_iterations", [0, 30])
def test_the_built_components_use_the_configured_transition(tmp_path: Path, max_iterations: int) -> None:
    """The settings reach the prompt pack (with the training case IDs) and the recorded mutation scope."""
    from autosaddler.v3.plugins.meta_are.plugin import build_meta_are_components

    mapping, _ = _settings_mapping(tmp_path)
    mapping.update(
        {
            "capability_phase_iterations": 0,
            "capability_transition_mode": "full_coverage",
            "capability_phase_max_iterations": max_iterations,
        }
    )
    store = _store(tmp_path / "store")
    components = build_meta_are_components(
        settings=mapping, base_dir=tmp_path, run_dir=store.run_dir, store=store, ledger=None
    )

    pack = components.prompt_pack
    assert pack.capability_transition_mode == "full_coverage"
    assert pack.capability_phase_max_iterations == max_iterations
    assert pack.train_case_ids == {"train-a", "train-b"}
    scope = components.resolved_entities["resolved/mutation_scope.json"]
    assert scope["capability_phase_iterations"] == 0
    assert scope["capability_transition_mode"] == "full_coverage"
    assert scope["capability_phase_max_iterations"] == max_iterations
    # The transition switches once every training case was sampled in an earlier iteration.
    _sample(store, 0, "train-a", "train-b")
    assert pack.patch_phase(0) == "capability"
    assert pack.patch_phase(1) == "steering"


def test_the_built_components_keep_the_iteration_schedule_without_transition_keys(tmp_path: Path) -> None:
    from autosaddler.v3.plugins.meta_are.plugin import build_meta_are_components

    mapping, _ = _settings_mapping(tmp_path)
    store = _store(tmp_path / "store")
    components = build_meta_are_components(
        settings=mapping, base_dir=tmp_path, run_dir=store.run_dir, store=store, ledger=None
    )

    assert components.prompt_pack.capability_transition_mode == "iterations"
    scope = components.resolved_entities["resolved/mutation_scope.json"]
    assert scope["capability_phase_iterations"] == 2
    assert "capability_transition_mode" not in scope and "capability_phase_max_iterations" not in scope
