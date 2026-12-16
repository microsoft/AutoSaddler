"""On Meta-ARE, V3's ActiveSaddler sessions get what the research branch gave them.

``record_activesaddler_prompt_parity.py`` recorded, from the research branch, what its Meta-ARE prompt pack rendered
for every session of three deterministic ActiveSaddler runs and for a set of direct renders (see
``activesaddler_prompt_parity.py``): system context, task prompt, skills, output schema, capabilities, and every
workspace file (session context, history and pattern registry, training evidence, prompt asset manifest). Here V3's
Meta-ARE plugin, through its variant for ActiveSaddler (the Meta-ARE prompt pack with the method's curriculum prompts
and Meta-ARE's curriculum contracts), renders the same sessions of the same runs.

With the research settings (``failure_rule: mean_score_below_half``, ``reflection_context: false``) every render must
be identical, except for the agreed change that every method chooses the working harness before the batch is
sampled: four shared prompt texts say so (``WORKING_HARNESS_FIRST``), so the research renders are edited by exactly
those replacements before the comparison. With V3's defaults, the only further differences allowed are those of
the agreed ``reflection_context`` change, listed in ``REFLECTION_CONTEXT_DIFFERENCES``. The ``failure_rule``
default cannot show here: these runs evaluate each case once, so a failed repetition and a mean score below 0.5 are
the same thing (the recipe tests cover the rule). The sequence of sessions must match too. This test never imports
V2.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from activesaddler_prompt_parity import (  # noqa: E402
    GOLDEN_DIR,
    SCENARIOS,
    direct_renders,
    execute,
    expand,
    meta_are_settings,
)
from activesaddler_scenarios import REFERENCE  # noqa: E402
from scenarios import Modules  # noqa: E402
from test_v3_activesaddler_matches_research import FakeScenarioPrompts  # noqa: E402
from test_v3_matches_v2 import v3_session_options  # noqa: E402

from autosaddler.v3.core.domain import Case, sha256_digest  # noqa: E402
from autosaddler.v3.core.ports import ScenarioComponents  # noqa: E402
from autosaddler.v3.methods.activesaddler import activesaddler_recipe  # noqa: E402
from autosaddler.v3.methods.activesaddler.prompts import CurriculumPromptOverlay  # noqa: E402
from autosaddler.v3.orchestrator import Orchestrator  # noqa: E402
from autosaddler.v3.plugins.meta_are.plugin import with_method_variants  # noqa: E402
from autosaddler.v3.plugins.meta_are.prompt_pack import MetaAREPromptPack  # noqa: E402

RESEARCH = {"failure_rule": "mean_score_below_half", "reflection_context": False}
DEFAULTS = {"failure_rule": "any_unsuccessful", "reflection_context": True}
# What V3's reflection_context (default true; agreed difference) changes in a reflect session: the curriculum's
# system context and reflection section, the pattern registry, how the batch was chosen, and the asset manifest
# listing those assets. Nothing else in any session may differ.
REFLECTION_CONTEXT_DIFFERENCES = (
    "system_context",
    "task_prompt",
    "workspace_files/.autosaddler/session_context.json",
    "workspace_files/.autosaddler/prompt_assets.json",
    "workspace_files/.autosaddler/curriculum/",
)


# Agreed difference: every method chooses the working harness before sampling the batch, so the evolution session
# no longer sees the batch. The research branch's texts and V3's, by prompt asset source.
WORKING_HARNESS_FIRST = {
    "shared/system/optimizer-invariants.md": [
        (
            "1. **Sample training cases.** The engine selects a recorded training batch\n"
            "\t according to the configured task-selection policy.\n"
            "2. **Select or compose a parent.**",
            "1. **Select or compose a parent.**",
        ),
        (
            "\t compatible units exposed by the plugin's composition contract.\n",
            "\t compatible units exposed by the plugin's composition contract.\n"
            "2. **Sample training cases.** The engine then selects a recorded training\n"
            "\t batch according to the configured task-selection policy.\n",
        ),
    ],
    "shared/prompts/evolve-method.md": [
        (
            "- compatibility with the current training batch and with other proposed\n\tsource candidates.\n",
            "- compatibility with other proposed source candidates.\n",
        ),
    ],
    "shared/skills/history-analysis/SKILL.md": [
        (
            "3. Read `current_batch.json`, then follow relevant case and iteration paths for\n"
            "\t the current training batch.\n",
            "3. When the session has a training batch (diagnosis and reflection), read\n"
            "\t `current_batch.json`, then follow relevant case and iteration paths for it.\n",
        ),
    ],
    "plugins/meta_are/prompts/evolve.md": [
        (
            "Read `.autosaddler/session_context.json` for the candidate IDs and current\n"
            "training case IDs. The first `parent_id` is materialized as the working Git\n"
            "base. Each",
            "Read `.autosaddler/session_context.json` for the candidate IDs. The first\n"
            "`parent_id` is materialized as the working Git base. Each",
        ),
    ],
}
V3_SOURCES = {
    "shared/system/optimizer-invariants.md": "prompting/methodology/system/optimizer-invariants.md",
    "shared/prompts/evolve-method.md": "prompting/methodology/prompts/evolve-method.md",
    "shared/skills/history-analysis/SKILL.md": "prompting/methodology/skills/history-analysis/SKILL.md",
    "plugins/meta_are/prompts/evolve.md": "plugins/meta_are/prompts/evolve.md",
}
V3_ROOT = Path(__file__).parents[3] / "src/autosaddler/v3"


def with_working_harness_first(render: dict[str, Any]) -> dict[str, Any]:
    """A research render as V3 gives it, with the shared texts of the working-harness-first change replaced."""
    if "spec" not in render:
        return render
    spec = dict(render["spec"])
    replacements = [pair for source in WORKING_HARNESS_FIRST.values() for pair in source]

    def edited(text: str) -> str:
        for old, new in replacements:
            text = text.replace(old, new)
        return text

    spec["system_context"] = edited(spec["system_context"])
    spec["task_prompt"] = edited(spec["task_prompt"])
    spec["skills"] = {name: edited(text) for name, text in spec["skills"].items()}
    files = dict(spec["workspace_files"])
    manifest = files.get(".autosaddler/prompt_assets.json")
    if manifest is not None:
        assets = []
        for asset in manifest["assets"]:
            if asset["source"] in V3_SOURCES:
                text = (V3_ROOT / V3_SOURCES[asset["source"]]).read_text(encoding="utf-8")
                asset = {**asset, "sha256": sha256_digest(text), "bytes": len(text.encode("utf-8"))}
            assets.append(asset)
        files[".autosaddler/prompt_assets.json"] = {
            **manifest,
            "assets": assets,
            "resolved": {
                "system_context_sha256": sha256_digest(spec["system_context"]),
                "task_prompt_sha256": sha256_digest(spec["task_prompt"]),
                "skill_sha256": {
                    name: sha256_digest(spec["skills"][name]) for name in manifest["resolved"]["skill_sha256"]
                },
            },
        }
    spec["workspace_files"] = files
    return {**render, "spec": spec}


def test_the_working_harness_replacements_are_the_whole_text_change() -> None:
    """Applied to the research branch's texts (in the goldens' asset manifests), they give V3's files exactly."""
    research = golden("direct")["renders"]
    recorded = {
        asset["source"]: asset
        for render in research
        if "spec" in render
        for asset in render["spec"]["workspace_files"][".autosaddler/prompt_assets.json"]["assets"]
    }
    for source, pairs in WORKING_HARNESS_FIRST.items():
        v3_text = (V3_ROOT / V3_SOURCES[source]).read_text(encoding="utf-8")
        research_text = v3_text
        for old, new in pairs:
            assert research_text.count(new) == 1
            research_text = research_text.replace(new, old)
        assert sha256_digest(research_text) == recorded[source]["sha256"], source


def renderer(options: dict[str, Any]):
    """Sessions rendered by Meta-ARE's variant for ActiveSaddler, as a configured ActiveSaddler run gets them."""

    def factory(store, train_case_ids):
        pack = MetaAREPromptPack(store=store, **meta_are_settings(train_case_ids))
        components = ScenarioComponents(
            name="meta_are",
            version="1",
            harness_space=None,  # type: ignore[arg-type]
            evaluator=None,  # type: ignore[arg-type]
            evidence_builder=None,  # type: ignore[arg-type]
            prompt_pack=pack,
            train_cases=tuple(Case(case_id, "train", {}) for case_id in train_case_ids),
            development_cases=(Case("parity-development", "development", {}),),
            required_capabilities=frozenset(),
        )
        method_variant = with_method_variants(components, store=store).method_variant
        assert method_variant is not None
        variant = method_variant("activesaddler", CurriculumPromptOverlay(**options))
        assert variant is not None
        return variant.prompt_pack.session

    return factory


def run_v3(options: dict[str, Any]):
    def run(run):
        recipe = activesaddler_recipe(
            run.policies, settings=run.settings, prompt_overlay=FakeScenarioPrompts(), **options
        )
        orchestrator = Orchestrator(
            store=run.store,
            scenario=run.scenario,
            provider=run.provider,
            recipe=recipe,
            budget=run.policies.budget,
            **v3_session_options(run.engine_options),
        )
        return orchestrator.run()

    return run


def golden(name: str) -> dict[str, Any]:
    record = expand(json.loads((GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8")))
    assert record["reference"] == REFERENCE
    return record


def expected_renders(name: str) -> list[dict[str, Any]]:
    return [with_working_harness_first(render) for render in golden(name)["renders"]]


def differences(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """The fields (and workspace files, as ``workspace_files/<path>``) in which two renders differ."""
    paths: list[str] = []
    for key in sorted(expected.keys() | actual.keys()):
        if key == "workspace_files":
            want, got = expected.get(key, {}), actual.get(key, {})
            paths += [f"{key}/{path}" for path in sorted(want.keys() | got.keys()) if want.get(path) != got.get(path)]
        elif expected.get(key) != actual.get(key):
            paths.append(key)
    return paths


def assert_same_renders(expected: list[dict], actual: list[dict], allowed=lambda render, path: False) -> None:
    assert [(item["kind"], item["iteration"]) for item in actual] == [
        (item["kind"], item["iteration"]) for item in expected
    ]
    for want, got in zip(expected, actual, strict=True):
        label = f"{want.get('case', want['kind'])} (iteration {want['iteration']})"
        assert got.get("error") == want.get("error"), label
        if "spec" not in want:
            continue
        unexpected = [path for path in differences(want["spec"], got["spec"]) if not allowed(want, path)]
        assert unexpected == [], f"{label} differs from the research branch at {unexpected}"


@pytest.mark.parametrize("spec", SCENARIOS, ids=[spec.name for spec in SCENARIOS])
def test_sessions_match_the_research_branch_with_its_settings(spec, tmp_path: Path) -> None:
    expected = golden(spec.name)

    actual = execute(spec, "v3", tmp_path / "run", renderer(RESEARCH), run_v3(RESEARCH))

    assert actual["status"] == expected["status"]
    assert_same_renders(expected_renders(spec.name), json.loads(json.dumps(actual["renders"])))


@pytest.mark.parametrize("spec", SCENARIOS, ids=[spec.name for spec in SCENARIOS])
def test_with_the_v3_defaults_only_the_reflection_differs(spec, tmp_path: Path) -> None:
    expected = golden(spec.name)

    actual = execute(spec, "v3", tmp_path / "run", renderer(DEFAULTS), run_v3(DEFAULTS))

    def allowed(render: dict, path: str) -> bool:
        return render["kind"] == "reflect" and path.startswith(REFLECTION_CONTEXT_DIFFERENCES)

    assert actual["status"] == expected["status"]
    assert_same_renders(expected_renders(spec.name), json.loads(json.dumps(actual["renders"])), allowed)
    reflections = [item for item in actual["renders"] if item["kind"] == "reflect"]
    assert reflections and all("Reflection Under ActiveSaddler" in item["spec"]["task_prompt"] for item in reflections)


def test_direct_renders_match_the_research_branch(tmp_path: Path) -> None:
    expected = golden("direct")

    actual = direct_renders(Modules.load("v3"), tmp_path / "direct", renderer(RESEARCH))

    assert [item["case"] for item in actual["renders"]] == [item["case"] for item in expected["renders"]]
    assert_same_renders(expected_renders("direct"), json.loads(json.dumps(actual["renders"])))


def test_goldens_cover_every_scenario() -> None:
    assert sorted(path.stem for path in GOLDEN_DIR.glob("*.json")) == sorted(
        [spec.name for spec in SCENARIOS] + ["direct"]
    )
