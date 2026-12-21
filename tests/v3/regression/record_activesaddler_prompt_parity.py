"""Record what the ActiveSaddler research branch's Meta-ARE prompt pack gives every session, as golden fixtures.

ActiveSaddler V2 lives on the ``feat/activesaddler`` branch (see ``activesaddler_scenarios.REFERENCE``). Check that
branch out somewhere, then run from this repository's root:

    uv run --extra dev python tests/v3/regression/record_activesaddler_prompt_parity.py <path-to-activesaddler-checkout>

The renders run in a separate Python process whose ``PYTHONPATH`` starts with the checkout's ``src``, so
``autosaddler.v2`` is the research branch's code and never this repository's. The fixtures are written to
``golden_activesaddler_prompts/``; ``test_v3_activesaddler_prompt_parity.py`` compares V3 against them without
importing V2. See ``activesaddler_prompt_parity.py`` for what is rendered.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--render":
        render(Path(sys.argv[2]))
        return
    if len(sys.argv) != 2:
        raise SystemExit("usage: record_activesaddler_prompt_parity.py <path-to-activesaddler-checkout>")
    checkout = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(HERE))
    from activesaddler_prompt_parity import GOLDEN_DIR, compact
    from activesaddler_scenarios import REFERENCE

    commit = subprocess.run(
        ["git", "rev-parse", "--short=7", "HEAD"], cwd=checkout, capture_output=True, text=True, check=True
    ).stdout.strip()
    if commit != REFERENCE["commit"]:
        raise SystemExit(f"Expected {REFERENCE['branch']} at {REFERENCE['commit']}, found {commit}")
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "renders.json"
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(checkout / "src"), str(HERE)])}
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--render", str(output)],
            cwd=directory,
            env=environment,
            check=True,
        )
        records = json.loads(output.read_text(encoding="utf-8"))
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for record in records:
        record["reference"] = dict(REFERENCE)
        path = GOLDEN_DIR / f"{record['scenario']}.json"
        path.write_text(json.dumps(compact(record), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{record['scenario']}: {len(record['renders'])} renders, status={record.get('status', '-')}")


def render(output: Path) -> None:
    """Runs in the child process: autosaddler is the research checkout's."""
    import autosaddler
    from activesaddler_prompt_parity import SCENARIOS, direct_renders, execute, meta_are_settings
    from scenarios import Modules

    from autosaddler.v2.core.engine import AutoSaddlerEngine
    from autosaddler.v2.plugins.meta_are.prompt_pack import MetaAREPromptPack

    source = Path(autosaddler.__file__).resolve()
    if not any(Path(path).resolve() in source.parents for path in os.environ["PYTHONPATH"].split(os.pathsep)[:1]):
        raise SystemExit(f"autosaddler was imported from {source}, not from the research checkout")

    def renderer(store, train_case_ids):
        return MetaAREPromptPack(store=store, **meta_are_settings(train_case_ids)).session

    def run_research(run):
        engine = AutoSaddlerEngine(
            store=run.store,
            scenario=run.scenario,
            provider=run.provider,
            policies=run.policies,
            **run.engine_options,
        )
        return engine.run()

    records = []
    with tempfile.TemporaryDirectory() as directory:
        for spec in SCENARIOS:
            records.append(execute(spec, "v2", Path(directory) / spec.name, renderer, run_research))
        records.append(direct_renders(Modules.load("v2"), Path(directory) / "direct", renderer))
    output.write_text(json.dumps(records), encoding="utf-8")


if __name__ == "__main__":
    main()
