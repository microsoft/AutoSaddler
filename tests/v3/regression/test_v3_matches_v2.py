"""V3's AutoSaddler recipe makes the same decisions as V2.

Each scenario recorded from V2 (see ``record_v2_golden.py``) is replayed with V3's orchestrator and the
AutoSaddler recipe in V2's step order (training tasks before the working harness). The normalized event logs,
paid work and results must match exactly. This test never imports V2.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from scenarios import GOLDEN_DIR, SCENARIOS, ScenarioRun, execute  # noqa: E402

from autosaddler.v3.methods.autosaddler import autosaddler_recipe  # noqa: E402
from autosaddler.v3.orchestrator import Orchestrator  # noqa: E402


def v3_session_options(engine_options: dict) -> dict:
    """Translate the V2 engine's session options into the orchestrator's."""
    diagnosis = engine_options.get("diagnosis_patch_timeout_seconds", 30.0)
    return {
        "session_timeouts": {
            "evolve": engine_options.get("selection_timeout_seconds") or diagnosis,
            "diagnose_patch": diagnosis,
            "reflect": engine_options.get("reflection_timeout_seconds") or diagnosis,
        },
        "session_retries": engine_options.get("session_retries", 2),
        "session_retry_backoff_seconds": engine_options.get("session_retry_backoff_seconds", 0.0),
    }


def run_v3(run: ScenarioRun, *, step_order: str = "tasks_first"):
    orchestrator = Orchestrator(
        store=run.store,
        scenario=run.scenario,
        provider=run.provider,
        recipe=autosaddler_recipe(run.policies, step_order=step_order),
        budget=run.policies.budget,
        **v3_session_options(run.engine_options),
    )
    return orchestrator.run()


@pytest.mark.parametrize("spec", SCENARIOS, ids=[spec.name for spec in SCENARIOS])
def test_v3_autosaddler_reproduces_v2_event_log(spec, tmp_path: Path) -> None:
    golden = json.loads((GOLDEN_DIR / f"{spec.name}.json").read_text(encoding="utf-8"))

    actual = json.loads(json.dumps(execute(spec, "v3", tmp_path / "run", run_v3), sort_keys=True))

    assert actual["invocations"] == golden["invocations"]
    assert actual["paid_work"] == golden["paid_work"]
    for expected_event, actual_event in zip(golden["events"], actual["events"], strict=False):
        assert actual_event == expected_event, f"first divergence at sequence {expected_event['sequence']}"
    assert len(actual["events"]) == len(golden["events"])


def test_goldens_cover_every_scenario() -> None:
    assert sorted(path.stem for path in GOLDEN_DIR.glob("*.json")) == sorted(spec.name for spec in SCENARIOS)
