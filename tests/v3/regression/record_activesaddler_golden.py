"""Record what the ActiveSaddler research branch decides, as golden event logs for the V3 regression tests.

ActiveSaddler V2 lives on the ``feat/activesaddler`` branch (see ``activesaddler_scenarios.REFERENCE``). Check that
branch out somewhere, then run from this repository's root:

    uv run --extra dev python tests/v3/regression/record_activesaddler_golden.py <path-to-activesaddler-checkout>

The script puts the checkout's ``src`` first on ``sys.path``, so ``autosaddler.v2`` is the research branch's code.
This is the only place that runs it; the V3 tests read the recorded files and never import V2.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: record_activesaddler_golden.py <path-to-activesaddler-checkout>")
    checkout = Path(sys.argv[1]).resolve()
    commit = subprocess.run(
        ["git", "rev-parse", "--short=7", "HEAD"], cwd=checkout, capture_output=True, text=True, check=True
    ).stdout.strip()
    sys.path.insert(0, str(checkout / "src"))
    sys.path.insert(1, str(Path(__file__).parent))
    for name in [name for name in sys.modules if name == "autosaddler" or name.startswith("autosaddler.")]:
        del sys.modules[name]

    from activesaddler_scenarios import GOLDEN_DIR, REFERENCE, SCENARIOS
    from scenarios import execute

    from autosaddler.v2.core.engine import AutoSaddlerEngine

    if not Path(sys.modules["autosaddler"].__file__).is_relative_to(checkout):
        raise SystemExit(f"autosaddler was not imported from {checkout}")
    if commit != REFERENCE["commit"]:
        raise SystemExit(f"Expected {REFERENCE['branch']} at {REFERENCE['commit']}, found {commit}")

    def run_research(run):
        engine = AutoSaddlerEngine(
            store=run.store,
            scenario=run.scenario,
            provider=run.provider,
            policies=run.policies,
            **run.engine_options,
        )
        return engine.run()

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for spec in SCENARIOS:
        with tempfile.TemporaryDirectory() as directory:
            record = execute(spec, "v2", Path(directory) / "run", run_research)
        record["reference"] = dict(REFERENCE)
        path = GOLDEN_DIR / f"{spec.name}.json"
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        statuses = [invocation["status"] for invocation in record["invocations"]]
        print(f"{spec.name}: {len(record['events'])} events, invocations={statuses}")


if __name__ == "__main__":
    main()
