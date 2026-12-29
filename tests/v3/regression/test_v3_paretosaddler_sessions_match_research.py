"""V3 renders every ParetoSaddler session on Meta-ARE exactly as the research branch did.

``record_paretosaddler_sessions.py`` ran the research branch's engine and Meta-ARE plugin on the deterministic run of
``pareto_meta_are_sessions`` and recorded each session the coding agent received: system context, task prompt,
skills, output schema, mutation label, capabilities and every workspace file (session context, history bundle,
training evidence, prompt provenance), plus each request to the Meta-ARE benchmark. This test runs the same inputs
through V3's orchestrator, the ParetoSaddler recipe and the Meta-ARE plugin's ParetoSaddler variant, and compares.
It never imports V2.

Only these documented differences are allowed (see "Differences from the research branch" in docs/v3-running.md);
``research_as_v3`` applies them to the recorded sessions:

1. Preparation is V3's ``prepare`` session kind; the research branch rendered it as its Pareto ``evolve`` session.
   Its prompts, skills, schema and workspace are the same.
2. Harness first: the Pareto optimizer invariants list "use the fixed current" before "sample training cases", as
   every V3 method picks the working harness before sampling the batch. That is the only edit of the research
   branch's Pareto methodology; the prompt provenance digests of the invariants and the system context follow it.
3. The Pareto methodology lives with the method: its prompt provenance source is
   ``methods/paretosaddler/methodology/...`` instead of ``shared/pareto/...`` (same contents and asset IDs).
4. The history manifest's ``event_snapshot_sha256`` digests the run's event log, whose format differs by design
   (V3 records the archive as an ``ExtensionStateChanged`` event, prices usage from ``ModelUsageObserved`` events,
   and so on). Every history file it lists, and the event count, must still match.
5. ``final_selection: pareto`` selects the archive's current member, where the research branch selected none: the
   evolution DAG's ``selected_candidate_id`` is the current member, whose node status is ``selected`` rather than
   ``current``.

The run's records are compared too: each ``IterationStarted`` (with its working candidate), the completed
iterations, ``snapshot.json``'s status and ``pareto`` state, and ``evolution_dag.json``. So is a run interrupted
after its budget was spent and then resumed: like the research branch, ParetoSaddler finishes the interrupted
iteration and starts no other.
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import pareto_meta_are_sessions as sessions  # noqa: E402

from autosaddler.v3.core.domain import canonical_json, sha256_digest  # noqa: E402
from autosaddler.v3.core.policies import (  # noqa: E402
    BudgetPolicy,
    FixedTaskSelectionPolicy,
    FullOnAcceptDevelopment,
    PolicyBundle,
)
from autosaddler.v3.methods.paretosaddler import paretosaddler_recipe  # noqa: E402
from autosaddler.v3.methods.paretosaddler.cost import Pricing  # noqa: E402
from autosaddler.v3.methods.paretosaddler.policies import (  # noqa: E402
    ParetoFinalSelection,
    ParetoScreenGate,
    ScoreAndCostObjective,
)
from autosaddler.v3.methods.paretosaddler.records import METHODOLOGY_ROOT, METHODOLOGY_SOURCE_PREFIX  # noqa: E402
from autosaddler.v3.orchestrator import Orchestrator  # noqa: E402
from autosaddler.v3.plugins.meta_are.evaluator import MetaAREEvaluator  # noqa: E402
from autosaddler.v3.plugins.meta_are.evidence import MetaAREEvidenceBuilder  # noqa: E402
from autosaddler.v3.plugins.meta_are.plugin import with_method_variants  # noqa: E402
from autosaddler.v3.plugins.meta_are.prompt_pack import MetaAREPromptPack  # noqa: E402

pytest.importorskip("numpy")

_RESEARCH_STEPS = """1. **Sample training cases.** The engine selects a recorded training batch
\t according to the configured task-selection policy.
2. **Use the fixed current.** The engine supplies the newest nondominated
\t archive member as the working base. From the second iteration, evolve may
\t prepare this fixed fork locally using eligible archive mechanisms.
"""
_V3_STEPS = """1. **Use the fixed current.** The engine supplies the newest nondominated
\t archive member as the working base.
2. **Sample training cases.** The engine selects a recorded training batch
\t according to the configured task-selection policy. From the second iteration, evolve may
\t prepare this fixed fork locally using eligible archive mechanisms.
"""
_RESEARCH_METHODOLOGY_SOURCE = "shared/pareto"
_INVARIANTS_ASSET = "methodology.pareto.system.invariants"


@pytest.fixture(scope="module")
def research() -> dict:
    return json.loads(sessions.FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def v3(tmp_path_factory) -> tuple[dict, object, object]:
    return _run_v3(tmp_path_factory.mktemp("pareto-sessions"))


def _run_v3(root: Path, provider=None) -> tuple[dict, object, object]:
    m = sessions.Modules.load("v3")
    run = sessions.build(m, root)
    if provider is not None:
        run.provider = provider(m)
    result = _orchestrator(run, run.provider, max_rollouts=1_000).run()
    return sessions.record(run), result, run.store


def _orchestrator(run, provider, *, max_rollouts: int, recipe=paretosaddler_recipe) -> Orchestrator:
    writable = tuple(PurePosixPath(path) for path in sessions.WRITABLE_PATHS)
    scenario = replace(
        run.scenario,
        evaluator=MetaAREEvaluator(**run.evaluator_options),
        evidence_builder=MetaAREEvidenceBuilder(store=run.store),
        prompt_pack=MetaAREPromptPack(
            store=run.store,
            writable_paths=writable,
            capability_phase_iterations=sessions.CAPABILITY_PHASE_ITERATIONS,
        ),
    )
    scenario = with_method_variants(
        scenario,
        store=run.store,
        # The research branch turned a timeout without priced usage into an execution error whenever pricing was set.
        pareto_evaluator=lambda: MetaAREEvaluator(
            **run.evaluator_options,
            timeout_without_complete_usage="execution_error",
            single_key_retries=True,
            cached_input_summary=True,
        ),
        pareto_prompt_pack=lambda support: MetaAREPromptPack(
            store=run.store,
            writable_paths=writable,
            capability_phase_iterations=sessions.CAPABILITY_PHASE_ITERATIONS,
            pareto=support,
        ),
    )
    objective = ScoreAndCostObjective(Pricing(**sessions.PRICING))
    policies = PolicyBundle(
        task_selection=FixedTaskSelectionPolicy(batch_size=2),
        gate=ParetoScreenGate({}, objective),
        development=FullOnAcceptDevelopment(),
        final_selection=ParetoFinalSelection("pareto", objective),
        objective=objective,
        budget=BudgetPolicy(max_rollouts=max_rollouts, max_iterations=sessions.MAX_ITERATIONS),
    )
    # The research engine's defaults: every session times out after the diagnosis timeout.
    return Orchestrator(
        store=run.store,
        scenario=scenario,
        provider=provider,
        recipe=recipe(policies, prepare_timeout_seconds=30.0),
        budget=policies.budget,
        session_timeouts={"evolve": 30.0, "select": 30.0, "diagnose_patch": 30.0, "reflect": 30.0},
    )


def research_as_v3(research: dict) -> list[dict]:
    """The recorded research sessions with the documented differences applied (see the module docstring)."""
    invariants = research["research_optimizer_invariants"]
    assert invariants.count(_RESEARCH_STEPS) == 1
    v3_invariants = invariants.replace(_RESEARCH_STEPS, _V3_STEPS)
    # Difference 2 is the only change to the research branch's Pareto methodology.
    assert (METHODOLOGY_ROOT / "system/optimizer-invariants.md").read_text(encoding="utf-8") == v3_invariants
    expected = []
    for session in research["sessions"]:
        session = json.loads(json.dumps(session))
        context = json.loads(session["workspace_files"][".autosaddler/session_context.json"])
        if session["kind"] == "evolve" and "fixed_current_candidate_id" in context:
            session["kind"] = "prepare"  # difference 1
        if invariants in session["system_context"]:
            session["system_context"] = session["system_context"].replace(invariants, v3_invariants)  # 2
        files = session["workspace_files"]
        assets = json.loads(files[".autosaddler/prompt_assets.json"])
        for asset in assets["assets"]:
            if asset["source"].startswith(f"{_RESEARCH_METHODOLOGY_SOURCE}/"):  # difference 3
                asset["source"] = METHODOLOGY_SOURCE_PREFIX + asset["source"].removeprefix(_RESEARCH_METHODOLOGY_SOURCE)
            if asset["asset_id"] == _INVARIANTS_ASSET:  # difference 2
                asset["sha256"] = sha256_digest(v3_invariants)
                asset["bytes"] = len(v3_invariants.encode("utf-8"))
        assets["resolved"]["system_context_sha256"] = sha256_digest(session["system_context"])
        files[".autosaddler/prompt_assets.json"] = canonical_json(assets) + "\n"
        expected.append(session)
    return expected


def _without_event_digest(session: dict) -> dict:
    """Difference 4: drop the history manifest's digest of the event log (the recorder already dropped it, as the
    research run's event log has timestamps)."""
    session = json.loads(json.dumps(session))
    manifest = json.loads(session["workspace_files"][".autosaddler/history/manifest.json"])
    manifest.pop("event_snapshot_sha256", None)
    session["workspace_files"][".autosaddler/history/manifest.json"] = manifest
    return session


def test_every_session_kind_and_phase_is_recorded(research) -> None:
    rendered = [
        (session["kind"], session["iteration"], session["mutation_label"]) for session in research_as_v3(research)
    ]
    assert rendered == [
        ("diagnose_patch", 0, "capability"),
        ("reflect", 0, None),
        ("prepare", 1, "capability"),
        ("diagnose_patch", 1, "capability"),
        ("reflect", 1, None),
        ("prepare", 2, "steering"),
        ("diagnose_patch", 2, "steering"),
        ("reflect", 2, None),
    ]


def test_v3_renders_each_session_as_the_research_branch(research, v3) -> None:
    record, _, _ = v3
    expected = research_as_v3(research)
    assert len(record["sessions"]) == len(expected)
    for index, (want, got) in enumerate(zip(expected, record["sessions"], strict=True)):
        label = f"session {index} ({want['kind']}, iteration {want['iteration']})"
        want, got = _without_event_digest(want), _without_event_digest(got)
        for key in ("kind", "iteration", "mutation_label", "capabilities", "output_schema"):
            assert got[key] == want[key], f"{label}: {key}"
        assert got["system_context"] == want["system_context"], f"{label}: system context"
        assert got["task_prompt"] == want["task_prompt"], f"{label}: task prompt"
        assert got["skills"] == want["skills"], f"{label}: skills"
        assert sorted(got["workspace_files"]) == sorted(want["workspace_files"]), f"{label}: workspace file names"
        for path in want["workspace_files"]:
            assert got["workspace_files"][path] == want["workspace_files"][path], f"{label}: {path}"


def test_v3_sends_the_research_branch_benchmark_requests(research, v3) -> None:
    """The same Meta-ARE runs, including the single-key retry of an invalid development run."""
    record, _, _ = v3
    assert record["runner_calls"] == research["runner_calls"]
    assert any(call["max_concurrent"] == 1 and "/single-retries/" in call["attempt_dir"] for call in record["runner_calls"])


def test_v3_ends_with_the_research_branch_archive(research, v3) -> None:
    _, result, store = v3
    result_record = store.read_json("result.json")
    assert result.iterations == research["result"]["iterations"]
    assert result_record["current_candidate_id"] == research["result"]["current_candidate_id"]
    assert result_record["archive_candidate_ids"] == research["result"]["archive_candidate_ids"]


class _EditingThenInvalidPreparation(sessions.RecordingAgent):
    """Edits the current in its first preparation, then names a donor that is not an archive member."""

    async def run(self, request):
        result = await super().run(request)
        output = dict(result.structured_output)
        if "donor_candidate_ids" in output and self.sessions[-1]["iteration"] == 1:
            output["donor_candidate_ids"] = ["sha256:" + "0" * 64]
            return replace(result, structured_output=output, raw_response=json.dumps(output, sort_keys=True))
        return result


def test_a_failed_preparation_that_edited_its_workspace_is_rejected_without_retry(tmp_path: Path) -> None:
    """The research branch's rule for preparation: a failed attempt that changed its workspace is not retried; the
    iteration ends with the current (V3 records it as a rejected preparation)."""
    from autosaddler.v3.methods.paretosaddler.components import PREPARATION_NAMESPACE

    record, _, store = _run_v3(tmp_path, _EditingThenInvalidPreparation)
    preparation = [
        event.payload
        for event in store.events_of_type("ExtensionStateChanged")
        if event.payload.get("namespace") == PREPARATION_NAMESPACE
    ][0]
    assert preparation["status"] == "rejected" and preparation["prepared_candidate_id"] is None
    assert "modifying" in preparation["rationale"]
    assert [(session["kind"], session["iteration"]) for session in record["sessions"]].count(("prepare", 1)) == 1
    completed = store.events_of_type("IterationCompleted")[1].payload
    assert completed["resulting_candidate_id"] == preparation["base_candidate_id"]


def research_records_as_v3(records: dict) -> dict:
    """The research branch's run records with difference 5 applied."""
    records = json.loads(json.dumps(records))
    dag = records["evolution_dag"]
    assert dag["selected_candidate_id"] is None
    dag["selected_candidate_id"] = dag["current_candidate_id"]
    for node in dag["nodes"]:
        if node["candidate_id"] == dag["current_candidate_id"]:
            assert node["status"] == "current"
            node["status"] = "selected"
    return records


def test_v3_records_the_research_branch_iterations_and_projections(research, v3) -> None:
    _, _, store = v3
    expected = research_records_as_v3(research["records"])
    got = sessions.run_records(store)
    assert {key: value for key, value in got.items() if key != "evolution_dag"} == {
        key: value for key, value in expected.items() if key != "evolution_dag"
    }
    assert got["iteration_started"][0]["working_candidate_id"]
    assert got["evolution_dag"] == expected["evolution_dag"]
    statuses = {node["status"] for node in got["evolution_dag"]["nodes"]}
    assert {"dominated", "declined", "selected"} <= statuses


def _interrupted_and_resumed(root: Path, recipe=paretosaddler_recipe) -> tuple[dict, dict, object, list]:
    m = sessions.Modules.load("v3")
    run = sessions.build(m, root, sessions.RESUME_RUN_ID)
    with pytest.raises(asyncio.CancelledError):
        _orchestrator(run, sessions.InterruptingAgent(m), max_rollouts=sessions.RESUME_MAX_ROLLOUTS, recipe=recipe).run()
    interrupted = sessions.run_records(run.store)
    result = _orchestrator(run, run.provider, max_rollouts=sessions.RESUME_MAX_ROLLOUTS, recipe=recipe).run()
    return interrupted, sessions.run_records(run.store), result, run.runner.calls


def test_v3_resumes_an_interrupted_iteration_after_the_budget_is_spent_as_the_research_branch(
    research, tmp_path: Path
) -> None:
    interrupted, resumed, result, runner_calls = _interrupted_and_resumed(tmp_path)
    expected = research["resume"]
    assert interrupted["completed_iterations"] == [0] and interrupted["run_interrupted"] == 1
    assert resumed["completed_iterations"] == [0, 1]
    for key in ("iteration_started", "completed_iterations", "run_interrupted", "snapshot_status", "snapshot_pareto"):
        assert interrupted[key] == expected["interrupted"][key], key
        assert resumed[key] == expected["resumed"][key], key
    assert result.iterations == expected["result_iterations"]
    assert runner_calls == expected["runner_calls"]


def test_without_resuming_started_iterations_the_spent_budget_stops_the_interrupted_iteration(tmp_path: Path) -> None:
    """The orchestrator's default (every other method): the budget check also applies to a resumed iteration."""

    def recipe(policies, **options):
        return replace(paretosaddler_recipe(policies, **options), resume_started_iterations=False)

    _, resumed, _, _ = _interrupted_and_resumed(tmp_path, recipe)
    assert resumed["completed_iterations"] == [0]
