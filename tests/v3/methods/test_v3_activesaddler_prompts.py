"""ActiveSaddler's curriculum prompts on the real plugins' prompt packs.

``tests/v3/regression/test_v3_activesaddler_prompt_parity.py`` compares every Meta-ARE session with the research
branch. These tests cover what it does not: the generic contracts on the benchmarks without their own (ClawMark and
Terminal-Bench 2), and the curriculum provenance (``test_v3_meta_are_plugin_integration.py`` checks that only ActiveSaddler's Meta-ARE runs, through
the plugin's variant for the method, record the Meta-ARE curriculum contracts).
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

import pytest

from autosaddler.v3.core.domain import sha256_digest
from autosaddler.v3.methods.activesaddler.prompts import (
    ASSET_ROOT,
    CurriculumPromptOverlay,
    curriculum_resolved_entities,
)
from autosaddler.v3.plugins.clawmark.prompt_pack import ClawMarkPromptPack
from autosaddler.v3.plugins.meta_are.prompt_pack import MetaAREPromptPack, curriculum_contracts
from autosaddler.v3.plugins.terminal_bench_2.prompt_pack import TerminalBench2PromptPack
from autosaddler.v3.storage.local import LocalRunStore

CURRICULUM = {
    "policy": "activesaddler",
    "prompt_overlay": "failure_pattern_curriculum",
    "batch_size": 2,
    "softmax_temperature": 0.15,
    "min_prob": 0.0,
    "ema_eta": 0.9,
}


def _store(tmp_path: Path) -> LocalRunStore:
    store = LocalRunStore(run_dir=tmp_path / "run", run_id="run")
    store.initialize(
        resolved_config={"schema_version": "autosaddler/v3"},
        resolved_entities={"resolved/component_graph.json": {"scenario": "test"}},
    )
    return store


def _clawmark(store: LocalRunStore) -> ClawMarkPromptPack:
    return ClawMarkPromptPack(
        store=store,
        writable_paths=(PurePosixPath("."),),
        forbidden_paths=(PurePosixPath("tasks"),),
        openclaw_config_path=PurePosixPath("config/clawopt-harness.yaml"),
        build_command="true",
        train_case_ids=["train-a", "train-b"],
        patch_phase_mode="mixed",
        capability_phase_max_iterations=0,
    )


def _meta_are(store: LocalRunStore) -> MetaAREPromptPack:
    return MetaAREPromptPack(
        store=store,
        writable_paths=(PurePosixPath("are/simulation/agents/default_agent"),),
        capability_phase_iterations=1,
    )


def _evidence(store: LocalRunStore, name: str, schema_version: str) -> dict:
    artifact = store.write_json(
        f"evidence/{name}/evidence.json", {"schema_version": schema_version, "case_records": []}, kind="evidence"
    )
    return {"uri": artifact.uri, "sha256": artifact.sha256}


def test_a_benchmark_without_its_own_contracts_gets_the_generic_ones(tmp_path: Path) -> None:
    store = _store(tmp_path)
    pack = CurriculumPromptOverlay(failure_rule="any_unsuccessful").wrap(_clawmark(store), store)
    evidence = _evidence(store, "before", "autosaddler-clawmark-evidence/v1")

    extraction = pack.session(
        "extract_patterns",
        {
            "iteration": 0,
            "candidate_ids": [sha256_digest("parent")],
            "train_case_ids": ["train-a"],
            "task_selection": {**CURRICULUM, "train_before_evidence": evidence, "train_after_evidence": evidence},
            "pre_patch_failures": [{"case_id": "train-a"}],
            "post_patch_failures": [],
            "existing_pattern_ids": [],
        },
    )

    contract = (ASSET_ROOT / "prompts/extract-patterns-contract.md").read_text()
    assert extraction.task_prompt.endswith(contract)
    assert extraction.output_schema["properties"]["schema_version"]["const"] == "autosaddler-pattern-extraction/v1"
    # The asset manifest lists what the session receives, not the reflection's task prompt it was derived from.
    manifest = json.loads(extraction.workspace_files[".autosaddler/prompt_assets.json"])
    asset_ids = [asset["asset_id"] for asset in manifest["assets"]]
    assert asset_ids == [
        "methodology.system.invariants",
        "clawmark.system",
        "methodology.system.curriculum",
        "methodology.prompt.extract_patterns",
        "methodology.prompt.extract_patterns.contract",
        "methodology.skill.history-analysis",
        "methodology.skill.symptom-extract",
        "methodology.skill.symptom-normalize",
    ]
    assert manifest["resolved"]["task_prompt_sha256"] == sha256_digest(extraction.task_prompt)
    assert ".autosaddler/curriculum/prompt_assets.json" not in extraction.workspace_files


def _terminal_bench_2(store: LocalRunStore) -> TerminalBench2PromptPack:
    project = PurePosixPath("harness")
    return TerminalBench2PromptPack(
        store=store,
        project_subdir=project,
        writable_paths=(project / "agents",),
        agent_import_paths=("agents.terminus",),
        terminus2_source=None,
        python_executable=Path("/opt/harbor/.venv/bin/python"),
        train_case_ids=["train-a", "train-b"],
        patch_phase_mode="mixed",
        capability_phase_max_iterations=0,
    )


def _extraction_context(before: dict, after: dict) -> dict:
    return {
        "iteration": 0,
        "candidate_ids": [sha256_digest("parent")],
        "train_case_ids": ["train-a"],
        "task_selection": {**CURRICULUM, "train_before_evidence": before, "train_after_evidence": after},
        "pre_patch_failures": [{"case_id": "train-a"}],
        "post_patch_failures": [],
        "existing_pattern_ids": [],
    }


def test_terminal_bench_2_gets_the_generic_contracts_and_reads_its_own_evidence(tmp_path: Path) -> None:
    from autosaddler.v3.plugins.terminal_bench_2.evidence import EVIDENCE_SCHEMA_VERSION

    store = _store(tmp_path)
    pack = CurriculumPromptOverlay(failure_rule="any_unsuccessful").wrap(_terminal_bench_2(store), store)
    before = _evidence(store, "before", EVIDENCE_SCHEMA_VERSION)
    after = _evidence(store, "after", EVIDENCE_SCHEMA_VERSION)

    extraction = pack.session("extract_patterns", _extraction_context(before, after))

    contract = (ASSET_ROOT / "prompts/extract-patterns-contract.md").read_text()
    assert extraction.task_prompt.endswith(contract)
    assert extraction.output_schema["properties"]["schema_version"]["const"] == "autosaddler-pattern-extraction/v1"
    assert (
        extraction.workspace_files[".autosaddler/training_evidence_before.json"]
        == (store.run_dir / before["uri"]).read_text()
    )
    assert (
        extraction.workspace_files[".autosaddler/training_evidence_after.json"]
        == (store.run_dir / after["uri"]).read_text()
    )
    # Composed from Terminal-Bench 2's reflection composition (``composed_session``).
    manifest = json.loads(extraction.workspace_files[".autosaddler/prompt_assets.json"])
    assert [asset["asset_id"] for asset in manifest["assets"]] == [
        "methodology.system.invariants",
        "terminal_bench_2.system",
        "methodology.system.curriculum",
        "methodology.prompt.extract_patterns",
        "methodology.prompt.extract_patterns.contract",
        "methodology.skill.history-analysis",
        "methodology.skill.symptom-extract",
        "methodology.skill.symptom-normalize",
    ]
    assert manifest["resolved"]["task_prompt_sha256"] == sha256_digest(extraction.task_prompt)
    # The benchmark reads the evidence (``read_evidence``): it checks its own evidence schema.
    foreign = _evidence(store, "foreign", "autosaddler-clawmark-evidence/v1")
    with pytest.raises(ValueError, match="Terminal-Bench 2 training evidence schema"):
        pack.session("extract_patterns", _extraction_context(before, foreign))


@pytest.mark.parametrize(
    ("plugin", "build", "diagnosis_phases"),
    [
        ("clawmark", _clawmark, ("capability", "mixed", "steering")),
        ("terminal_bench_2", _terminal_bench_2, ("capability", "mixed", "steering")),
    ],
)
def test_the_curriculum_extends_every_composition_of_a_benchmark_without_contracts(
    tmp_path: Path, plugin: str, build, diagnosis_phases: tuple[str, ...]
) -> None:
    store = _store(tmp_path)
    base = build(store)

    entities = CurriculumPromptOverlay(failure_rule="any_unsuccessful").provenance(
        base, plugin_name=plugin, contracts={}
    )

    compositions = entities["resolved/prompts/curriculum/compositions.json"]
    assert compositions["plugin"] == plugin
    assert set(compositions["compositions"]) == {
        "evolve.curriculum",
        *(f"diagnose_patch.{phase}.curriculum" for phase in diagnosis_phases),
        "reflect.curriculum",
        "extract_patterns",
        "decide_arm",
        "score_arms",
    }
    # Each is the benchmark's composition (``prompt_compositions``) with the curriculum assets.
    reflect = base.prompt_compositions()["reflect"]
    decide = compositions["compositions"]["decide_arm"]
    assert [asset["asset_id"] for asset in decide["assets"]] == [
        *(asset.asset_id for asset in reflect.system_assets),
        "methodology.system.curriculum",
        "methodology.prompt.decide_arm",
        "methodology.prompt.decide_arm.contract",
        *(asset.asset_id for assets in reflect.skill_assets.values() for asset in assets),
    ]
    assert entities["resolved/prompts/curriculum/assets.json"]["plugin"] == plugin


def test_meta_are_supplies_the_research_contracts(tmp_path: Path) -> None:
    store = _store(tmp_path)
    # What Meta-ARE's variant for ActiveSaddler builds with the method's support.
    pack = CurriculumPromptOverlay(failure_rule="any_unsuccessful").prompt_pack(
        _meta_are(store), store, curriculum_contracts()
    )
    context = {"iteration": 1, "candidate_ids": [sha256_digest("parent")], "task_selection": CURRICULUM}

    decision = pack.session("decide_arm", context)

    assert decision.task_prompt.endswith(
        "# Meta-ARE Arm Decision Contract (Plugin-specific)\n\n"
        "Return the decision using the supplied Meta-ARE arm decision schema.\n"
    )
    assert decision.output_schema["properties"]["schema_version"]["const"] == "autosaddler-meta-are-arm-decision/v1"
    # Wrapped as a prompt overlay (a benchmark without a variant), the same pack gets the generic contracts.
    generic = CurriculumPromptOverlay(failure_rule="any_unsuccessful").wrap(_meta_are(store), store)
    assert generic.session("decide_arm", context).output_schema["properties"]["schema_version"]["const"] == (
        "autosaddler-arm-decision/v1"
    )


def test_the_curriculum_provenance_is_laid_out_as_in_the_research_branch(tmp_path: Path) -> None:
    store = _store(tmp_path)

    entities = curriculum_resolved_entities(
        _meta_are(store), plugin_name="meta_are", reflection_context=False, contracts=curriculum_contracts()
    )

    sources = {asset["source"] for asset in entities["resolved/prompts/curriculum/assets.json"]["assets"]}
    kinds = ("decide_arm", "extract_patterns", "score_arms")
    assert {f"plugins/meta_are/curriculum/prompts/{kind}.md" for kind in kinds} <= sources
    assert "shared/curriculum_methodology/skills/progress-scoring/SKILL.md" in sources
    assert all(path.startswith("resolved/prompts/curriculum/") for path in entities)
    # As in the research branch (reflection_context: false adds no reflect composition).
    assert set(entities["resolved/prompts/curriculum/compositions.json"]["compositions"]) == {
        "evolve.curriculum",
        "diagnose_patch.capability.curriculum",
        "diagnose_patch.steering.curriculum",
        "extract_patterns",
        "decide_arm",
        "score_arms",
    }
    with_reflection = curriculum_resolved_entities(
        _meta_are(store), plugin_name="meta_are", reflection_context=True, contracts=curriculum_contracts()
    )
    assert "reflect.curriculum" in with_reflection["resolved/prompts/curriculum/compositions.json"]["compositions"]
