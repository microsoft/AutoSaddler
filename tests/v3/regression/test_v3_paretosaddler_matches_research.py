"""V3's ParetoSaddler recipe makes the same decisions as the research branch.

Each scenario recorded from the research branch (see ``record_paretosaddler_golden.py``) is replayed with V3's
orchestrator and the ParetoSaddler recipe. The normalized event logs, paid work and results must match, including
every bootstrap joint support (the screen uses numpy's random numbers exactly as the research branch does). This
test never imports V2.

The recipe runs with its intentional changes undone:

* Prompts: no Pareto prompt overlay; the ``prepare`` session is the benchmark's ``evolve`` session, as the research
  branch built it (I-26 gives preparation its own session kind in V3).

and the golden logs are mapped onto V3's record formats, each mapping a documented difference:

* ``IterationStarted`` has no ``working_candidate_id`` (V3 records the working harness in the iteration's steps).
* ``ParetoArchiveUpdated`` is an ``ExtensionStateChanged`` with namespace ``autosaddler.pareto.archive``
  (no new core event type).
* ``Cost`` has no ``cached_input_tokens``/``uncached_input_tokens`` in V3 (usage records keep them). Artifacts
  that serialize costs therefore differ in bytes; their digests are not compared (their content is, through the
  events that carry it).
* With ``final_selection: pareto`` the research branch selects no single candidate; V3 always records a
  ``BestCandidateSelected``, here the archive's current member, and reports it as the selected candidate.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from pareto_scenarios import GOLDEN_DIR, PRICING, SCENARIOS  # noqa: E402
from scenarios import ScenarioRun, execute  # noqa: E402

from autosaddler.v3.methods.paretosaddler import paretosaddler_recipe  # noqa: E402
from autosaddler.v3.methods.paretosaddler.cost import Pricing  # noqa: E402
from autosaddler.v3.methods.paretosaddler.policies import (  # noqa: E402
    ParetoFinalSelection,
    ParetoScreenGate,
    ScoreAndCostObjective,
)
from autosaddler.v3.orchestrator import Orchestrator  # noqa: E402

pytest.importorskip("numpy")

_ARCHIVE_NAMESPACE = "autosaddler.pareto.archive"


class _ResearchPreparationPrompts:
    """The research branch's prompts: preparation is built as the benchmark's ``evolve`` session."""

    name = "research-preparation"

    def wrap(self, prompt_pack, store):
        return _EvolveAsPreparation(prompt_pack)


class _EvolveAsPreparation:
    def __init__(self, base) -> None:
        self.base = base

    def session(self, kind, context):
        return self.base.session("evolve" if kind == "prepare" else kind, context)


def run_v3(run: ScenarioRun):
    objective = ScoreAndCostObjective(Pricing(**PRICING))
    policies = replace(
        run.policies,
        objective=objective,
        gate=ParetoScreenGate(dict(run.engine_options["pareto_screen"]), objective),
        final_selection=ParetoFinalSelection(run.engine_options["final_selection"], objective),
    )
    recipe = paretosaddler_recipe(
        policies,
        # The research engine's defaults: every session times out after the diagnosis timeout.
        prepare_timeout_seconds=30.0,
        prompt_overlay=_ResearchPreparationPrompts(),
    )
    orchestrator = Orchestrator(
        store=run.store,
        scenario=run.scenario,
        provider=run.provider,
        recipe=recipe,
        budget=run.policies.budget,
        # The research engine's defaults: every session times out after the diagnosis timeout.
        session_timeouts={"evolve": 30.0, "diagnose_patch": 30.0, "reflect": 30.0},
        session_retries=2,
        session_retry_backoff_seconds=0.0,
    )
    return orchestrator.run()


def v3_expectation(golden: dict) -> dict:
    """Map the research branch's golden log onto V3's record formats (see the module docstring)."""
    events = []
    for event in golden["events"]:
        event_type, payload = event["event_type"], _drop_cost_breakdown(event["payload"])
        if event_type == "IterationStarted":
            payload = {key: value for key, value in payload.items() if key != "working_candidate_id"}
        elif event_type == "ParetoArchiveUpdated":
            event_type, payload = "ExtensionStateChanged", {"namespace": _ARCHIVE_NAMESPACE, **payload}
        events.append({**event, "event_type": event_type, "payload": payload})
    return {**golden, "events": events}


def _pareto_selection_as_research(actual: dict) -> dict:
    """With ``final_selection: pareto``, drop V3's single-candidate selection so the archive-only result compares."""
    events = [event for event in actual["events"] if event["event_type"] != "BestCandidateSelected"]
    for sequence, event in enumerate(events, start=events[0]["sequence"]):
        event["sequence"] = sequence
        payload = event["payload"]
        if event["event_type"] == "OptimizationCompleted":
            payload["candidate_id"] = None
        if event["event_type"] == "RunCompleted":
            payload["selected_candidate_id"] = None
            payload["development_score"] = None
    for invocation in actual["invocations"]:
        if invocation["status"] == "completed":
            invocation["result"]["selected_candidate_id"] = None
            invocation["result"]["development_score"] = None
    return {**actual, "events": events}


# Artifact kinds whose bytes include serialized costs.
_COST_ARTIFACT_KINDS = frozenset({"evaluation", "session-result"})


def _drop_cost_breakdown(value):
    if isinstance(value, dict):
        is_cost = {"rollouts", "sessions", "currency_amount"} <= value.keys()
        is_cost_artifact = value.get("kind") in _COST_ARTIFACT_KINDS and "uri" in value
        return {
            key: _drop_cost_breakdown(item)
            for key, item in value.items()
            if not (is_cost and key in {"cached_input_tokens", "uncached_input_tokens"})
            and not (is_cost_artifact and key in {"sha256", "bytes"})
        }
    if isinstance(value, list):
        return [_drop_cost_breakdown(item) for item in value]
    return value


@pytest.mark.parametrize("spec", SCENARIOS, ids=[spec.name for spec in SCENARIOS])
def test_v3_paretosaddler_reproduces_research_event_log(spec, tmp_path: Path) -> None:
    golden = v3_expectation(json.loads((GOLDEN_DIR / f"{spec.name}.json").read_text(encoding="utf-8")))

    actual = json.loads(json.dumps(execute(spec, "v3", tmp_path / "run", run_v3), sort_keys=True))
    actual = {
        **actual,
        "events": [{**event, "payload": _drop_cost_breakdown(event["payload"])} for event in actual["events"]],
    }
    if spec.name == "final_selection_pareto":
        actual = _pareto_selection_as_research(actual)

    assert actual["invocations"] == golden["invocations"]
    assert actual["paid_work"] == golden["paid_work"]
    for expected_event, actual_event in zip(golden["events"], actual["events"], strict=False):
        assert actual_event == expected_event, f"first divergence at sequence {expected_event['sequence']}"
    assert len(actual["events"]) == len(golden["events"])


def test_goldens_cover_every_scenario() -> None:
    assert sorted(path.stem for path in GOLDEN_DIR.glob("*.json")) == sorted(spec.name for spec in SCENARIOS)
