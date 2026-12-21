"""Record what the ParetoSaddler research branch decides, as golden event logs for the V3 regression test.

Run from the repository root, pointing at a checkout of the research branch (``feat/paretosaddler``):

    uv run --extra dev --extra pareto python tests/v3/regression/record_paretosaddler_golden.py /path/to/research/src

The research branch's sources go first on ``sys.path`` here only, so ``autosaddler.v2`` is its V2 engine. This is
the only place that runs it; the V3 test reads the recorded files and never imports V2. Re-record only when the
research branch's behaviour is intentionally the new reference.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def _run_research(run):
    from autosaddler.v2.core.engine import AutoSaddlerEngine

    options = {key: value for key, value in run.engine_options.items() if key != "pareto_screen"}
    engine = AutoSaddlerEngine(
        store=run.store, scenario=run.scenario, provider=run.provider, policies=run.policies, **options
    )
    return engine.run()


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: record_paretosaddler_golden.py RESEARCH_SRC_DIR")
    research_src = Path(sys.argv[1]).resolve()
    if not (research_src / "autosaddler" / "v2" / "core" / "engine.py").is_file():
        raise SystemExit(f"{research_src} is not the research branch's src directory")
    sys.path.insert(0, str(research_src))
    sys.path.insert(1, str(Path(__file__).parent))
    for name in [name for name in sys.modules if name == "autosaddler" or name.startswith("autosaddler.")]:
        del sys.modules[name]

    import autosaddler.v2.core.policies as research_policies
    from pareto_scenarios import GOLDEN_DIR, SCENARIOS
    from scenarios import execute

    if not hasattr(research_policies, "ParetoAcceptance"):
        raise SystemExit("The imported V2 engine is not the research branch's")
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for spec in SCENARIOS:
        with tempfile.TemporaryDirectory() as directory:
            record = execute(spec, "v2", Path(directory) / "run", _run_research)
        path = GOLDEN_DIR / f"{spec.name}.json"
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        statuses = [invocation["status"] for invocation in record["invocations"]]
        print(f"{spec.name}: {len(record['events'])} events, invocations={statuses}")


if __name__ == "__main__":
    main()
