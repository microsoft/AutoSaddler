"""V3's ActiveSaddler recipe makes the same decisions as the ActiveSaddler research branch.

Each scenario recorded from the research branch (see ``record_activesaddler_golden.py``) is replayed with V3's
orchestrator and the ActiveSaddler recipe. The normalized event logs, paid work and results must match exactly. This
test never imports V2.

The recipe's intentional changes are undone here: the research branch's failure rule (mean score below 0.5), no
curriculum context for the reflection, and no prompt overlay, because the fake scenario's prompt pack renders the
curriculum sessions itself (as the research branch's tests did).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from activesaddler_scenarios import GOLDEN_DIR, REFERENCE, SCENARIOS, ActiveSaddlerRun  # noqa: E402
from scenarios import execute  # noqa: E402
from test_v3_matches_v2 import v3_session_options  # noqa: E402

from autosaddler.v3.methods.activesaddler import activesaddler_recipe  # noqa: E402
from autosaddler.v3.orchestrator import Orchestrator  # noqa: E402


class FakeScenarioPrompts:
    """No overlay: the fake scenario's prompt pack already renders the curriculum sessions."""

    name = "fake_scenario_prompts"

    def wrap(self, prompt_pack, store):
        del store
        return prompt_pack


def research_recipe(run: ActiveSaddlerRun):
    return activesaddler_recipe(
        run.policies,
        settings=run.settings,
        failure_rule="mean_score_below_half",
        reflection_context=False,
        prompt_overlay=FakeScenarioPrompts(),
    )


def run_v3(run: ActiveSaddlerRun):
    orchestrator = Orchestrator(
        store=run.store,
        scenario=run.scenario,
        provider=run.provider,
        recipe=research_recipe(run),
        budget=run.policies.budget,
        **v3_session_options(run.engine_options),
    )
    return orchestrator.run()


@pytest.mark.parametrize("spec", SCENARIOS, ids=[spec.name for spec in SCENARIOS])
def test_v3_activesaddler_reproduces_research_event_log(spec, tmp_path: Path) -> None:
    golden = json.loads((GOLDEN_DIR / f"{spec.name}.json").read_text(encoding="utf-8"))
    assert golden["reference"] == REFERENCE

    actual = json.loads(json.dumps(execute(spec, "v3", tmp_path / "run", run_v3), sort_keys=True))

    assert actual["invocations"] == golden["invocations"]
    assert actual["paid_work"] == golden["paid_work"]
    for expected_event, actual_event in zip(golden["events"], actual["events"], strict=False):
        assert actual_event == expected_event, f"first divergence at sequence {expected_event['sequence']}"
    assert len(actual["events"]) == len(golden["events"])


def test_goldens_cover_every_scenario() -> None:
    assert sorted(path.stem for path in GOLDEN_DIR.glob("*.json")) == sorted(spec.name for spec in SCENARIOS)
