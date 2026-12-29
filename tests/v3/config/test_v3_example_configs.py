"""The V3 example configs referenced by docs/v3-running.md stay valid as the config schema and plugins change."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from autosaddler.v3.config.models import RunConfig
from autosaddler.v3.config.registry import _objective_policies, default_registry
from autosaddler.v3.plugins.clawmark.config import _DEFAULTS as CLAWMARK_DEFAULTS
from autosaddler.v3.plugins.clawmark.config import _REQUIRED_KEYS as CLAWMARK_REQUIRED
from autosaddler.v3.plugins.meta_are.config import _EXPECTED_KEYS as META_ARE_KEYS
from autosaddler.v3.plugins.meta_are.config import _OPTIONAL_KEYS as META_ARE_OPTIONAL
from autosaddler.v3.plugins.terminal_bench_2.config import _DEFAULTS as TB2_DEFAULTS
from autosaddler.v3.plugins.terminal_bench_2.config import _REQUIRED_KEYS as TB2_REQUIRED

CONFIGS = Path(__file__).parents[3] / "configs/v3"
# The settings keys each example must use, so the documented configs fail here rather than at a user's first run.
SCENARIO_KEYS: dict[str, tuple[set[str], set[str]]] = {
    "meta_are": (META_ARE_KEYS, META_ARE_KEYS | META_ARE_OPTIONAL.keys()),
    "clawmark": (CLAWMARK_REQUIRED, CLAWMARK_REQUIRED | CLAWMARK_DEFAULTS.keys()),
    "terminal_bench_2": (TB2_REQUIRED, TB2_REQUIRED | TB2_DEFAULTS.keys()),
}


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda path: path.name)
def test_example_configs_load_and_name_registered_components(path: Path) -> None:
    config = RunConfig.load(path)
    registry = default_registry()
    registry.resolve("scenarios", config.scenario.type)
    registry.resolve("providers", config.provider.type)
    method = registry.resolve("methods", config.method.type)
    for kind, name in (
        ("task_selection", config.optimization.task_selection.type),
        ("development", config.optimization.development.type),
    ):
        registry.resolve(kind, name)
    # Builds the objective, gate and final selection, and checks them against each other and the method.
    _objective_policies(config, registry, method)
    if config.scenario.type in SCENARIO_KEYS:
        required, allowed = SCENARIO_KEYS[config.scenario.type]
        keys = set(yaml.safe_load(path.read_text())["scenario"]["settings"])
        assert required <= keys <= allowed
