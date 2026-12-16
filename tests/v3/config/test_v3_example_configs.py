"""The V3 example configs referenced by docs/v3-running.md stay valid as the config schema and plugins change."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from autosaddler.v3.config.models import RunConfig
from autosaddler.v3.config.registry import _objective_policies, default_registry
from autosaddler.v3.core.policies import BudgetPolicy, PolicyBundle
from autosaddler.v3.plugins.clawmark.config import _DEFAULTS as CLAWMARK_DEFAULTS
from autosaddler.v3.plugins.clawmark.config import _REQUIRED_KEYS as CLAWMARK_REQUIRED
from autosaddler.v3.plugins.meta_are.config import _CAPABILITY_TRANSITION_KEYS as META_ARE_TRANSITION_KEYS
from autosaddler.v3.plugins.meta_are.config import _EXPECTED_KEYS as META_ARE_KEYS
from autosaddler.v3.plugins.meta_are.config import _OPTIONAL_KEYS as META_ARE_OPTIONAL
from autosaddler.v3.plugins.terminal_bench_2.config import _DEFAULTS as TB2_DEFAULTS
from autosaddler.v3.plugins.terminal_bench_2.config import _REQUIRED_KEYS as TB2_REQUIRED

CONFIGS = Path(__file__).parents[3] / "configs/v3"
# The settings keys each example must use, so the documented configs fail here rather than at a user's first run.
SCENARIO_KEYS: dict[str, tuple[set[str], set[str]]] = {
    "meta_are": (META_ARE_KEYS, META_ARE_KEYS | META_ARE_OPTIONAL.keys() | META_ARE_TRANSITION_KEYS),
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


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda path: path.name)
def test_example_configs_build_their_method_recipe(path: Path) -> None:
    """Policy and method settings (for example ParetoSaddler's pricing and screen) are checked by their factories."""
    config = RunConfig.load(path)
    registry = default_registry()
    optimization = config.optimization
    method = registry.resolve("methods", config.method.type)
    objective, gate, final_selection = _objective_policies(config, registry, method)
    policies = PolicyBundle(
        task_selection=registry.resolve("task_selection", optimization.task_selection.type)(
            batch_size=optimization.task_selection.batch_size, seed=optimization.task_selection.seed
        ),
        gate=gate,
        development=registry.resolve("development", optimization.development.type)(),
        final_selection=final_selection,
        objective=objective,
        budget=BudgetPolicy(max_rollouts=1, max_iterations=1),
    )
    session_timeouts = {
        "evolve": optimization.selection_timeout_seconds,
        "select": optimization.selection_timeout_seconds,
        "diagnose_patch": optimization.diagnosis_patch_timeout_seconds,
        "reflect": optimization.reflection_timeout_seconds,
    }
    recipe = method.factory(policies, config.method.settings, session_timeouts)
    recipe.validate()
    assert recipe.method == config.method.type


# The public Meta-ARE commit the V3 GAIA2 configs pin (a descendant of the V2 configs' 395d1dd).
META_ARE_REVISION = "dbf3f59cab650a4cc076923bc580b6851e9fb299"


@pytest.mark.parametrize(
    "name", ["meta_are_smoke.yaml", "meta_are_activesaddler_smoke.yaml", "meta_are_activesaddler_full.yaml"]
)
def test_gaia2_configs_pin_the_public_meta_are_commit(name: str) -> None:
    assert yaml.safe_load((CONFIGS / name).read_text())["scenario"]["settings"]["base_revision"] == META_ARE_REVISION


def test_activesaddler_full_config_mirrors_the_research_branch() -> None:
    """The research branch's configs/v2/meta_are_activesaddler_full.yaml, in V3's layout."""
    text = (CONFIGS / "meta_are_activesaddler_full.yaml").read_text()
    value = yaml.safe_load(text)
    assert value["method"] == {
        "type": "activesaddler",
        "settings": {
            "softmax_temperature": 0.15,
            "min_prob": 0.0,
            "ema_eta": 0.9,
            "pattern_extraction_timeout_seconds": 3600,
            "arm_scoring_timeout_seconds": 3600,
        },
    }
    # The defaults apply: failure_rule is the research branch's; the commented line shows its reflection_context.
    assert "failure_rule:" not in text.replace("# failure_rule defaults to", "")
    assert "# reflection_context: false" in text
    optimization = value["optimization"]
    assert optimization["task_selection"] == {"type": "epoch_shuffled", "batch_size": 3, "seed": 42}
    assert optimization["budget"] == {"max_rollouts": 30000, "max_iterations": 2000}
    assert (
        optimization["diagnosis_patch_timeout_seconds"],
        optimization["selection_timeout_seconds"],
        optimization["reflection_timeout_seconds"],
        optimization["session_retries"],
        optimization["session_retry_backoff_seconds"],
    ) == (18000, 1800, 3600, 2, 15)
    settings = value["scenario"]["settings"]
    assert (
        settings["capability_phase_iterations"],
        settings["capability_transition_mode"],
        settings["capability_phase_max_iterations"],
    ) == (0, "full_coverage", 0)
    assert (settings["model"], settings["judge_model"], settings["reasoning_effort"], settings["max_concurrent"]) == (
        "gpt-5.5",
        "gpt-5.5",
        "xhigh",
        3,
    )
    assert settings["train_manifest"] == "../datasets/GAIA2/train.json"
    assert settings["development_manifest"] == "../datasets/GAIA2/val.json"
    assert value["provider"]["type"] == "copilot"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda path: path.name)
def test_example_configs_name_only_public_endpoints_and_relative_paths(path: Path) -> None:
    text = path.read_text()
    assert "/mnt/" not in text
    for url in (word for word in text.split() if word.startswith(("http://", "https://"))):
        assert url.startswith(("https://api.openai.com/", "https://api.anthropic.com", "https://github.com/")), url


def test_meta_are_paretosaddler_examples_use_the_research_scope_and_the_cached_input_revision() -> None:
    """The ParetoSaddler examples mirror the research branch's configs (its wider ``are/simulation/apps`` scope) on the
    public Meta-ARE commit that records cached input tokens; the other Meta-ARE examples keep their scope."""
    from autosaddler.v3.plugins.meta_are.config import APPROVED_WRITABLE_PATHS, RESEARCH_WRITABLE_PATHS

    pareto = sorted(CONFIGS.glob("meta_are_paretosaddler_*.yaml"))
    assert [path.name for path in pareto] == ["meta_are_paretosaddler_full.yaml", "meta_are_paretosaddler_smoke.yaml"]
    for path in sorted(CONFIGS.glob("meta_are*.yaml")):
        settings = yaml.safe_load(path.read_text())["scenario"]["settings"]
        expected = RESEARCH_WRITABLE_PATHS if path in pareto else APPROVED_WRITABLE_PATHS
        assert settings["writable_paths"] == [item.as_posix() for item in expected], path.name
        assert settings["base_revision"] == "dbf3f59cab650a4cc076923bc580b6851e9fb299", path.name


def test_meta_are_paretosaddler_full_example_mirrors_the_research_full_config() -> None:
    config = RunConfig.load(CONFIGS / "meta_are_paretosaddler_full.yaml")
    settings = config.scenario.settings
    assert config.method.type == "paretosaddler"
    assert settings["train_manifest"].endswith("GAIA2/train.json")
    assert settings["development_manifest"].endswith("GAIA2/val.json")
    assert (settings["repetitions"], settings["max_concurrent"], settings["capability_phase_iterations"]) == (3, 3, 25)
    assert settings["timeout_without_complete_usage"] == "execution_error"
    assert config.optimization.budget.max_rollouts == 30000
    assert config.optimization.budget.max_iterations == 2000
    assert config.optimization.final_selection.settings == {"mode": "pareto"}
    assert config.optimization.objective.settings["pricing"] == {
        "input_usd_per_million": 5.0,
        "cached_input_usd_per_million": 0.5,
        "output_usd_per_million": 30.0,
    }
    assert config.provider.settings["provider"]["base_url"] == "https://api.openai.com/v1"
