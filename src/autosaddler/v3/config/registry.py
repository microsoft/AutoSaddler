from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import EntryPoint, PackageNotFoundError, entry_points, version
from pathlib import Path
from typing import Any, Literal, cast

from autosaddler.v3.config.models import RunConfig
from autosaddler.v3.core.domain import JsonValue
from autosaddler.v3.core.policies import (
    BudgetPolicy,
    EpochShuffledTaskSelectionPolicy,
    FixedTaskSelectionPolicy,
    FullOnAcceptDevelopment,
    MatchedValidStrictImprovement,
    MeanDevelopmentRanking,
    PolicyBundle,
    ScoreObjective,
    V1EpochShuffledTaskSelectionPolicy,
)
from autosaddler.v3.core.ports import AgentProvider, ScenarioComponents
from autosaddler.v3.methods.activesaddler import FAILURE_RULES, activesaddler_recipe
from autosaddler.v3.methods.activesaddler.curriculum import CURRICULUM_SETTINGS
from autosaddler.v3.methods.autosaddler import PARENT_SELECTIONS, autosaddler_recipe
from autosaddler.v3.orchestrator import Orchestrator, Recipe
from autosaddler.v3.orchestrator.recipe import RecordedPromptOverlay, adapt_scenario, uses_prompt_overlay
from autosaddler.v3.plugins.api import (
    SCENARIO_PLUGIN_API_VERSION,
    SCENARIO_PLUGIN_ENTRY_POINT_GROUP,
    ScenarioFactory,
    ScenarioPlugin,
    validate_scenario_plugin,
)
from autosaddler.v3.plugins.fake import FakeScenarioSettings, build_fake_components
from autosaddler.v3.plugins.clawmark.plugin import build_clawmark_components
from autosaddler.v3.plugins.terminal_bench_2.plugin import build_terminal_bench_2_components
from autosaddler.v3.plugins.meta_are.plugin import build_meta_are_components
from autosaddler.v3.providers.claude import ClaudeAgentProvider, ClaudeProviderConfig
from autosaddler.v3.providers.codex import CodexAgentProvider, CodexProviderConfig, codex_runtime
from autosaddler.v3.providers.copilot import (
    CopilotAgentProvider,
    CopilotCustomProviderConfig,
    CopilotProviderConfig,
)
from autosaddler.v3.providers.fake import FakeAgentProvider, PaidWorkLedger
from autosaddler.v3.storage.local import LocalRunStore, TransitionHook

_PROVIDER_SDK_DISTRIBUTIONS = {
    "claude": "claude-agent-sdk",
    "copilot": "github-copilot-sdk",
}


@dataclass(frozen=True, slots=True)
class Runtime:
    config: RunConfig
    store: LocalRunStore
    scenario: ScenarioComponents
    provider: AgentProvider
    policies: PolicyBundle
    recipe: Recipe
    orchestrator: Orchestrator
    ledger: PaidWorkLedger


# Builds an objective from its settings.
ObjectiveFactory = Callable[[Mapping[str, JsonValue]], Any]
# Builds a gate or a final selection from its settings and the run's objective.
PolicyFactory = Callable[[Mapping[str, JsonValue], Any], Any]
# Builds a method's recipe from the run's policies, its method settings and the configured session timeouts.
MethodFactory = Callable[[PolicyBundle, Mapping[str, JsonValue], Mapping[str, float]], Recipe]


@dataclass(frozen=True, slots=True)
class PolicyRegistration:
    """A gate or final selection, and the objectives it supports."""

    factory: PolicyFactory
    objectives: frozenset[str]


@dataclass(frozen=True, slots=True)
class MethodRegistration:
    """A method's recipe factory, and the gates and final selections its recipe accepts."""

    factory: MethodFactory
    gates: frozenset[str]
    final_selections: frozenset[str]


@dataclass(frozen=True, slots=True)
class ScenarioRegistration:
    plugin: ScenarioPlugin
    source: Literal["builtin", "entry_point"]
    entry_point_group: str | None = None
    entry_point_name: str | None = None
    entry_point_value: str | None = None
    distribution_name: str | None = None
    distribution_version: str | None = None

    def resolved_entity(self, scenario: ScenarioComponents) -> Mapping[str, JsonValue]:
        if scenario.name != self.plugin.name:
            raise ValueError(
                f"Scenario factory for {self.plugin.name!r} returned components named {scenario.name!r}"
            )
        entry_point_record: Mapping[str, JsonValue] | None = None
        distribution_record: Mapping[str, JsonValue] | None = None
        if self.source == "entry_point":
            entry_point_record = {
                "group": self.entry_point_group,
                "name": self.entry_point_name,
                "value": self.entry_point_value,
            }
            distribution_record = {
                "name": self.distribution_name,
                "version": self.distribution_version,
            }
        return {
            "schema_version": "autosaddler-scenario-runtime/v1",
            "scenario": {"name": scenario.name, "version": scenario.version},
            "plugin": {
                "api_version": self.plugin.api_version,
                "source": self.source,
                "entry_point": entry_point_record,
                "distribution": distribution_record,
            },
        }


class Registry:
    def __init__(self) -> None:
        self.scenarios: dict[str, ScenarioFactory] = {}
        self.scenario_registrations: dict[str, ScenarioRegistration] = {}
        self.providers: dict[str, Callable[..., AgentProvider]] = {}
        self.task_selection: dict[
            str,
            Callable[
                ...,
                FixedTaskSelectionPolicy | EpochShuffledTaskSelectionPolicy | V1EpochShuffledTaskSelectionPolicy,
            ],
        ] = {}
        self.objectives: dict[str, ObjectiveFactory] = {}
        self.gates: dict[str, PolicyRegistration] = {}
        self.development: dict[str, Callable[[], FullOnAcceptDevelopment]] = {}
        self.final_selections: dict[str, PolicyRegistration] = {}
        self.methods: dict[str, MethodRegistration] = {}

    def resolve(self, family: str, name: str):
        values = cast(dict[str, Any], getattr(self, family))
        if name not in values:
            raise ValueError(f"Unknown registry name {family}.{name}")
        return values[name]

    def register_scenario(self, registration: ScenarioRegistration) -> None:
        name = registration.plugin.name
        if name in self.scenarios:
            raise ValueError(f"Duplicate scenario plugin name: {name}")
        self.scenarios[name] = registration.plugin.factory
        self.scenario_registrations[name] = registration

    def scenario_registration(self, name: str) -> ScenarioRegistration:
        if name not in self.scenario_registrations:
            raise ValueError(f"Unknown registry name scenarios.{name}")
        return self.scenario_registrations[name]


def default_registry() -> Registry:
    registry = Registry()
    registry.register_scenario(_builtin_scenario("fake", _fake_scenario))
    registry.register_scenario(_builtin_scenario("meta_are", build_meta_are_components))
    registry.register_scenario(_builtin_scenario("clawmark", build_clawmark_components))
    registry.register_scenario(_builtin_scenario("terminal_bench_2", build_terminal_bench_2_components))
    _register_external_scenarios(registry)
    registry.providers.update(
        {
            "fake": lambda *, ledger, settings: _fake_provider(ledger, settings),
            "claude": _registered_claude_provider,
            "codex": _registered_codex_provider,
            "copilot": _registered_copilot_provider,
        }
    )
    registry.task_selection["fixed"] = lambda *, batch_size, seed: FixedTaskSelectionPolicy(batch_size=batch_size)
    registry.task_selection["epoch_shuffled"] = lambda *, batch_size, seed: EpochShuffledTaskSelectionPolicy(
        batch_size=batch_size,
        seed=seed,
    )
    registry.task_selection["v1_epoch_shuffled"] = lambda *, batch_size, seed: V1EpochShuffledTaskSelectionPolicy(
        batch_size=batch_size,
        seed=seed,
    )
    registry.objectives["score"] = _score_objective
    registry.gates["strict_improvement"] = PolicyRegistration(_strict_improvement_gate, frozenset({"score"}))
    registry.development["full_on_accept"] = FullOnAcceptDevelopment
    registry.final_selections["best_on_development"] = PolicyRegistration(
        _best_on_development, frozenset({"score"})
    )
    registry.methods["autosaddler"] = MethodRegistration(
        _autosaddler_method,
        gates=frozenset({"strict_improvement"}),
        final_selections=frozenset({"best_on_development"}),
    )
    registry.methods["activesaddler"] = MethodRegistration(
        _activesaddler_method,
        gates=frozenset({"strict_improvement"}),
        final_selections=frozenset({"best_on_development"}),
    )
    # ParetoSaddler registers its objective, gate, final selection and method; imported here, as the package
    # imports the components and orchestrator (it imports numpy only when its screen runs).
    from autosaddler.v3.methods.paretosaddler.policies import register as register_paretosaddler

    register_paretosaddler(registry)
    return registry


def _score_objective(settings: Mapping[str, JsonValue]) -> ScoreObjective:
    _no_settings(settings, "optimization.objective.settings for score")
    return ScoreObjective()


def _strict_improvement_gate(settings: Mapping[str, JsonValue], objective: Any) -> MatchedValidStrictImprovement:
    """Keep a change only if its mean score over the matched valid training observations is strictly higher."""
    _no_settings(settings, "optimization.gate.settings for strict_improvement")
    return MatchedValidStrictImprovement()


def _best_on_development(settings: Mapping[str, JsonValue], objective: Any) -> MeanDevelopmentRanking:
    """Return the candidate with the highest mean development score; ties go to the latest (or earliest) one."""
    extra = sorted(settings.keys() - {"tie_break"})
    if extra:
        raise ValueError(f"Invalid keys at optimization.final_selection.settings for best_on_development: {extra}")
    tie_break = settings.get("tie_break", "latest")
    if tie_break not in ("latest", "earliest"):
        raise ValueError("optimization.final_selection.settings.tie_break must be 'latest' or 'earliest'")
    return MeanDevelopmentRanking(tie_break=cast(str, tie_break))


def _no_settings(settings: Mapping[str, JsonValue], label: str) -> None:
    if settings:
        raise ValueError(f"Invalid keys at {label}: {sorted(settings)}")


def _autosaddler_method(
    policies: PolicyBundle, settings: Mapping[str, JsonValue], session_timeouts: Mapping[str, float]
) -> Recipe:
    extra = sorted(settings.keys() - {"parent_selection"})
    if extra:
        raise ValueError(f"Invalid keys at method.settings for autosaddler: extra={extra}")
    parent_selection = settings.get("parent_selection", "accepted_pool")
    if parent_selection not in PARENT_SELECTIONS:
        raise ValueError(f"method.settings.parent_selection must be one of {list(PARENT_SELECTIONS)}")
    return autosaddler_recipe(policies, parent_selection=cast(str, parent_selection))


_ACTIVESADDLER_OPTIONS = ("failure_rule", "reflection_context")


def _activesaddler_method(
    policies: PolicyBundle, settings: Mapping[str, JsonValue], session_timeouts: Mapping[str, float]
) -> Recipe:
    if type(policies.task_selection) is not EpochShuffledTaskSelectionPolicy:
        raise ValueError("method activesaddler requires optimization.task_selection.type epoch_shuffled")
    extra = sorted(settings.keys() - {*CURRICULUM_SETTINGS, *_ACTIVESADDLER_OPTIONS})
    if extra:
        raise ValueError(f"Invalid keys at method.settings for activesaddler: extra={extra}")
    failure_rule = settings.get("failure_rule", "mean_score_below_half")
    if failure_rule not in FAILURE_RULES:
        raise ValueError(f"method.settings.failure_rule must be one of {list(FAILURE_RULES)}")
    reflection_context = settings.get("reflection_context", True)
    if not isinstance(reflection_context, bool):
        raise ValueError("method.settings.reflection_context must be a boolean")
    return activesaddler_recipe(
        policies,
        settings={key: value for key, value in settings.items() if key not in _ACTIVESADDLER_OPTIONS},
        failure_rule=cast(str, failure_rule),
        reflection_context=reflection_context,
    )


def _builtin_scenario(name: str, factory: ScenarioFactory) -> ScenarioRegistration:
    return ScenarioRegistration(
        plugin=ScenarioPlugin(
            name=name,
            api_version=SCENARIO_PLUGIN_API_VERSION,
            factory=factory,
        ),
        source="builtin",
    )


def _scenario_entry_points() -> tuple[EntryPoint, ...]:
    return tuple(entry_points(group=SCENARIO_PLUGIN_ENTRY_POINT_GROUP))


def _register_external_scenarios(registry: Registry) -> None:
    discovered = sorted(
        _scenario_entry_points(),
        key=lambda item: (item.name, item.value),
    )
    for entry_point in discovered:
        try:
            loaded = entry_point.load()
        except Exception as error:
            raise RuntimeError(
                f"Failed to load scenario plugin entry point {entry_point.name!r}"
            ) from error
        plugin = validate_scenario_plugin(loaded, entry_point_name=entry_point.name)
        distribution = entry_point.dist
        if distribution is None:
            raise RuntimeError(
                f"Scenario plugin entry point {entry_point.name!r} has no owning distribution"
            )
        distribution_name = distribution.metadata.get("Name")
        if not distribution_name or not distribution.version:
            raise RuntimeError(
                f"Scenario plugin entry point {entry_point.name!r} has incomplete distribution metadata"
            )
        registry.register_scenario(
            ScenarioRegistration(
                plugin=plugin,
                source="entry_point",
                entry_point_group=SCENARIO_PLUGIN_ENTRY_POINT_GROUP,
                entry_point_name=entry_point.name,
                entry_point_value=entry_point.value,
                distribution_name=distribution_name,
                distribution_version=distribution.version,
            )
        )


def _fake_scenario(*, settings, base_dir, run_dir, store, ledger) -> ScenarioComponents:
    del base_dir
    return build_fake_components(
        settings=_fake_settings(settings),
        run_dir=run_dir,
        store=store,
        ledger=ledger,
    )


def _registered_claude_provider(*, ledger, settings) -> ClaudeAgentProvider:
    del ledger
    return _claude_provider(settings)


def _registered_copilot_provider(*, ledger, settings) -> CopilotAgentProvider:
    del ledger
    return _copilot_provider(settings)


def _registered_codex_provider(*, ledger, settings) -> CodexAgentProvider:
    del ledger
    required = {"model", "reasoning_effort"}
    missing = sorted(required - settings.keys())
    extra = sorted(settings.keys() - required - {"executable", "sandbox_mode"})
    if missing or extra:
        raise ValueError(f"Invalid keys at provider.settings for codex: missing={missing}, extra={extra}")
    return CodexAgentProvider(
        CodexProviderConfig(
            model=_string(settings["model"], "provider.settings.model"),
            reasoning_effort=_optional_string(settings["reasoning_effort"], "provider.settings.reasoning_effort"),
            executable=_string(settings.get("executable", "codex"), "provider.settings.executable"),
            sandbox_mode=_optional_string(settings.get("sandbox_mode"), "provider.settings.sandbox_mode"),
        )
    )


def validate_run_id(run_id: str, label: str = "run_id") -> None:
    """Reject a run ID that is not one safe path segment under the run root."""
    if not run_id or "/" in run_id or ".." in run_id:
        raise ValueError(f"{label} must be one safe path segment")


def build_runtime(
    config_path: Path,
    *,
    run_id: str,
    transition_hook: TransitionHook | None = None,
    registry: Registry | None = None,
) -> Runtime:
    validate_run_id(run_id)
    config = RunConfig.load(config_path.resolve())
    if config.storage.type != "local":
        raise ValueError(f"Unknown registry name storage.{config.storage.type}")
    registry = registry or default_registry()
    scenario_factory = registry.resolve("scenarios", config.scenario.type)
    scenario_registration = registry.scenario_registration(config.scenario.type)
    provider_factory = registry.resolve("providers", config.provider.type)
    task_selection_factory = registry.resolve("task_selection", config.optimization.task_selection.type)
    development_factory = registry.resolve("development", config.optimization.development.type)
    method = cast(MethodRegistration, registry.resolve("methods", config.method.type))
    objective, gate, final_selection = _objective_policies(config, registry, method)
    # The method's recipe is built and checked before the run directory and the scenario (which may start processes,
    # for example ClawMark's router) exist.
    policies = PolicyBundle(
        task_selection=task_selection_factory(
            batch_size=config.optimization.task_selection.batch_size,
            seed=config.optimization.task_selection.seed,
        ),
        gate=gate,
        development=development_factory(),
        final_selection=final_selection,
        objective=objective,
        budget=BudgetPolicy(
            max_rollouts=config.optimization.budget.max_rollouts,
            max_iterations=config.optimization.budget.max_iterations,
            rollout_scope=config.optimization.budget.rollout_scope,
        ),
    )
    session_timeouts = {
        "evolve": config.optimization.selection_timeout_seconds,
        "select": config.optimization.selection_timeout_seconds,
        "diagnose_patch": config.optimization.diagnosis_patch_timeout_seconds,
        "reflect": config.optimization.reflection_timeout_seconds,
    }
    recipe = method.factory(policies, config.method.settings, session_timeouts)
    recipe.validate()

    run_dir = config.storage.run_root / run_id
    store = LocalRunStore(run_dir=run_dir, run_id=run_id, transition_hook=transition_hook)
    ledger = PaidWorkLedger(run_dir / "audit/fake_paid_work.jsonl")
    scenario = scenario_factory(
        settings=config.scenario.settings,
        base_dir=config_path.parent,
        run_dir=run_dir,
        store=store,
        ledger=ledger,
    )
    if scenario.name != scenario_registration.plugin.name:
        raise ValueError(
            f"Scenario factory for {scenario_registration.plugin.name!r} "
            f"returned components named {scenario.name!r}"
        )
    if scenario.required_method is not None and scenario.required_method != recipe.method:
        raise ValueError(
            f"{scenario.name!r} with these settings runs only with method {scenario.required_method!r}, "
            f"not {config.method.type!r}"
        )
    # A benchmark with its own variant for the method uses it; record the variant's provenance. The capabilities and
    # features the run needs are those of the components it uses.
    scenario = adapt_scenario(scenario, recipe)
    missing_capabilities = sorted(scenario.required_capabilities - config.provider.capabilities)
    if missing_capabilities:
        raise ValueError(f"Configured provider lacks required capabilities: {missing_capabilities}")
    provider = provider_factory(ledger=ledger, settings=config.provider.settings)
    missing_features = sorted(feature for feature in recipe.scenario_features if not getattr(scenario, feature))
    if missing_features:
        raise ValueError(
            f"method {config.method.type!r} needs scenario features {missing_features}; "
            f"{scenario.name!r} does not provide them"
        )
    if recipe.parameters.get("parent_selection") == "latest_node" and not scenario.selection_session:
        raise ValueError(
            "method.settings.parent_selection latest_node needs a scenario with a select session; "
            f"{scenario.name!r} has none, so use accepted_pool"
        )
    resolved_entities = _resolved_entities(
        config,
        scenario,
        policies,
        scenario_registration,
        recipe,
    )
    store.initialize(resolved_config=config.as_mapping(), resolved_entities=resolved_entities)
    orchestrator = Orchestrator(
        store=store,
        scenario=scenario,
        provider=provider,
        recipe=recipe,
        budget=policies.budget,
        session_timeouts=session_timeouts,
        session_retries=config.optimization.session_retries,
        session_retry_backoff_seconds=config.optimization.session_retry_backoff_seconds,
    )
    # The components the run uses: the orchestrator's, with the method's prompt overlay when it applies.
    return Runtime(config, store, orchestrator.scenario, provider, policies, recipe, orchestrator, ledger)


def _fake_settings(value: Mapping[str, JsonValue]) -> FakeScenarioSettings:
    expected = {"baseline", "target_component", "improved_text", "train_case_ids", "development_case_ids"}
    missing = sorted(expected - value.keys())
    extra = sorted(value.keys() - expected)
    if missing or extra:
        raise ValueError(f"Invalid keys at scenario.settings: missing={missing}, extra={extra}")
    baseline = value["baseline"]
    train = value["train_case_ids"]
    development = value["development_case_ids"]
    if not isinstance(baseline, Mapping) or any(
        not isinstance(key, str) or not isinstance(text, str) for key, text in baseline.items()
    ):
        raise TypeError("scenario.settings.baseline must map strings to strings")
    if not isinstance(train, list) or any(not isinstance(item, str) for item in train):
        raise TypeError("scenario.settings.train_case_ids must be a list of strings")
    if not isinstance(development, list) or any(not isinstance(item, str) for item in development):
        raise TypeError("scenario.settings.development_case_ids must be a list of strings")
    return FakeScenarioSettings(
        baseline=cast(Mapping[str, str], baseline),
        target_component=_string(value["target_component"], "scenario.settings.target_component"),
        improved_text=_string(value["improved_text"], "scenario.settings.improved_text"),
        train_case_ids=tuple(train),
        development_case_ids=tuple(development),
    )


def _fake_provider(ledger: PaidWorkLedger, settings: Mapping[str, JsonValue]) -> FakeAgentProvider:
    if settings:
        raise ValueError(f"Invalid keys at provider.settings for fake: {sorted(settings)}")
    return FakeAgentProvider(ledger)


def _claude_provider(settings: Mapping[str, JsonValue]) -> ClaudeAgentProvider:
    expected = {"model", "effort", "permission_mode", "base_url"}
    _exact_settings(settings, expected, "claude")
    return ClaudeAgentProvider(
        ClaudeProviderConfig(
            model=_string(settings["model"], "provider.settings.model"),
            effort=_optional_string(settings["effort"], "provider.settings.effort"),
            permission_mode=_string(settings["permission_mode"], "provider.settings.permission_mode"),
            base_url=_string(settings["base_url"], "provider.settings.base_url"),
        )
    )


def _copilot_provider(settings: Mapping[str, JsonValue]) -> CopilotAgentProvider:
    required = {"model", "reasoning_effort"}
    missing = sorted(required - settings.keys())
    extra = sorted(settings.keys() - required - {"provider", "tools"})
    if missing or extra:
        raise ValueError(f"Invalid keys at provider.settings for copilot: missing={missing}, extra={extra}")
    return CopilotAgentProvider(
        CopilotProviderConfig(
            model=_string(settings["model"], "provider.settings.model"),
            reasoning_effort=_optional_string(settings["reasoning_effort"], "provider.settings.reasoning_effort"),
            provider=_copilot_custom_provider(settings.get("provider")),
            tools=_copilot_tools(settings.get("tools", "base")),
        )
    )


def _copilot_tools(value: JsonValue) -> str:
    if value not in ("base", "extended"):
        raise ValueError("provider.settings.tools for copilot must be 'base' or 'extended'")
    return str(value)


def _copilot_custom_provider(value: JsonValue | None) -> CopilotCustomProviderConfig | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("provider.settings.provider must be a mapping")
    expected = {"type", "base_url", "wire_api", "model_id", "wire_model"}
    _exact_settings(value, expected, "copilot custom provider")
    return CopilotCustomProviderConfig(
        type=_string(value["type"], "provider.settings.provider.type"),
        base_url=_string(value["base_url"], "provider.settings.provider.base_url"),
        wire_api=_string(value["wire_api"], "provider.settings.provider.wire_api"),
        model_id=_string(value["model_id"], "provider.settings.provider.model_id"),
        wire_model=_string(value["wire_model"], "provider.settings.provider.wire_model"),
    )


def _resolved_entities(
    config: RunConfig,
    scenario: ScenarioComponents,
    policies: PolicyBundle,
    scenario_registration: ScenarioRegistration,
    recipe: Recipe,
) -> Mapping[str, str | Mapping[str, JsonValue]]:
    common: dict[str, str | Mapping[str, JsonValue]] = {
        "resolved/component_graph.json": {
            "schema_version": "autosaddler-component-graph/v1",
            "scenario": {"name": scenario.name, "version": scenario.version},
            "provider": config.provider.type,
            "components": ["harness_space", "evaluator", "evidence_builder", "prompt_pack"],
        },
        "resolved/scenario_runtime.json": scenario_registration.resolved_entity(scenario),
        "resolved/recipe.json": cast(Mapping[str, JsonValue], recipe.describe()),
        "resolved/provider_runtime.json": _provider_runtime(config.provider.type, config.provider.settings),
        "resolved/policies.json": {
            "task_selection": config.optimization.task_selection.type,
            "objective": _named_record(config.optimization.objective),
            "gate": _named_record(config.optimization.gate),
            "development": config.optimization.development.type,
            "final_selection": _named_record(config.optimization.final_selection),
            "budget": {
                "max_rollouts": policies.budget.max_rollouts,
                "max_iterations": policies.budget.max_iterations,
                **({"rollout_scope": policies.budget.rollout_scope} if policies.budget.rollout_scope != "all" else {}),
            },
        },
        "resolved/schemas/observations.json": {
            "$id": "autosaddler-observation/v1",
            "type": "object",
            "required": ["observation_id", "candidate_id", "case_id", "split", "disposition"],
        },
        "resolved/schemas/session_outputs.json": {
            "$id": "autosaddler-session-outputs/v1",
            "kinds": list(recipe.session_kinds)
            or [
                "select" if config.method.settings.get("parent_selection") == "latest_node" else "evolve",
                "diagnose_patch",
                "reflect",
                *sorted(recipe.session_timeouts),
            ],
        },
    }
    overlap = sorted(common.keys() & recipe.resolved_entities.keys())
    if overlap:
        raise ValueError(f"Recipe resolved entities collide with common entities: {overlap}")
    common.update(recipe.resolved_entities)
    # A prompt overlay records its provenance for a benchmark it wraps (one without a variant for the method).
    if isinstance(recipe.prompt_overlay, RecordedPromptOverlay) and uses_prompt_overlay(scenario, recipe):
        overlay_entities = recipe.prompt_overlay.resolved_entities(scenario)
        overlap = sorted(common.keys() & overlay_entities.keys())
        if overlap:
            raise ValueError(f"Prompt overlay resolved entities collide with common entities: {overlap}")
        common.update(overlay_entities)
    overlap = sorted(common.keys() & scenario.resolved_entities.keys())
    if overlap:
        raise ValueError(f"Scenario resolved entities collide with common entities: {overlap}")
    return {**common, **scenario.resolved_entities}


def _objective_policies(config: RunConfig, registry: Registry, method: MethodRegistration) -> tuple[Any, Any, Any]:
    """The run's objective, gate and final selection, checked against each other and against the method."""
    optimization = config.optimization
    objective_factory = cast(ObjectiveFactory, registry.resolve("objectives", optimization.objective.type))
    gate = cast(PolicyRegistration, registry.resolve("gates", optimization.gate.type))
    final = cast(PolicyRegistration, registry.resolve("final_selections", optimization.final_selection.type))
    for label, name, registration in (
        ("gate", optimization.gate.type, gate),
        ("final_selection", optimization.final_selection.type, final),
    ):
        if optimization.objective.type not in registration.objectives:
            raise ValueError(
                f"optimization.{label} {name!r} does not support objective {optimization.objective.type!r}; "
                f"it supports {sorted(registration.objectives)}"
            )
    if optimization.gate.type not in method.gates:
        raise ValueError(
            f"method {config.method.type!r} does not accept gate {optimization.gate.type!r}; "
            f"use one of {sorted(method.gates)}"
        )
    if optimization.final_selection.type not in method.final_selections:
        raise ValueError(
            f"method {config.method.type!r} does not accept final_selection {optimization.final_selection.type!r}; "
            f"use one of {sorted(method.final_selections)}"
        )
    objective = objective_factory(optimization.objective.settings)
    return (
        objective,
        gate.factory(optimization.gate.settings, objective),
        final.factory(optimization.final_selection.settings, objective),
    )


def _named_record(value: Any) -> Mapping[str, JsonValue]:
    return {"type": value.type, **({"settings": dict(value.settings)} if value.settings else {})}


def _provider_runtime(
    provider_type: str,
    settings: Mapping[str, JsonValue] | None = None,
) -> Mapping[str, JsonValue]:
    if provider_type == "codex":
        executable = _string((settings or {}).get("executable", "codex"), "provider.settings.executable")
        return {
            "schema_version": "autosaddler-provider-runtime/v1",
            "provider_type": provider_type,
            "sdk": None,
            "cli": codex_runtime(executable),
        }
    distribution = _PROVIDER_SDK_DISTRIBUTIONS.get(provider_type)
    sdk: Mapping[str, JsonValue] | None = None
    if distribution is not None:
        try:
            sdk_version = version(distribution)
        except PackageNotFoundError as error:
            raise RuntimeError(f"Provider SDK distribution is not installed: {distribution}") from error
        sdk = {"distribution": distribution, "version": sdk_version}
    return {
        "schema_version": "autosaddler-provider-runtime/v1",
        "provider_type": provider_type,
        "sdk": sdk,
    }


def _exact_settings(value: Mapping[str, JsonValue], expected: set[str], provider: str) -> None:
    missing = sorted(expected - value.keys())
    extra = sorted(value.keys() - expected)
    if missing or extra:
        raise ValueError(f"Invalid keys at provider.settings for {provider}: missing={missing}, extra={extra}")


def _string(value: JsonValue, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{path} must be a non-empty string")
    return value


def _optional_string(value: JsonValue, path: str) -> str | None:
    if value is None:
        return None
    return _string(value, path)
