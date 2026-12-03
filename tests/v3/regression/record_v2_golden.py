"""Record what AutoSaddler V2 decides today, as golden event logs for the V3 regression tests.

Run from the repository root:

    uv run --extra dev python tests/v3/regression/record_v2_golden.py

This is the only place that runs V2. The V3 tests read the recorded files and never import V2.
Re-record only when V2's behaviour is intentionally the new reference.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from scenarios import GOLDEN_DIR, SCENARIOS, execute  # noqa: E402


def _run_v2(run):
    from autosaddler.v2.core.engine import AutoSaddlerEngine

    engine = AutoSaddlerEngine(
        store=run.store,
        scenario=run.scenario,
        provider=run.provider,
        policies=run.policies,
        **run.engine_options,
    )
    return engine.run()


def main() -> None:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for spec in SCENARIOS:
        with tempfile.TemporaryDirectory() as directory:
            record = execute(spec, "v2", Path(directory) / "run", _run_v2)
        path = GOLDEN_DIR / f"{spec.name}.json"
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        statuses = [invocation["status"] for invocation in record["invocations"]]
        print(f"{spec.name}: {len(record['events'])} events, invocations={statuses}")


if __name__ == "__main__":
    main()
