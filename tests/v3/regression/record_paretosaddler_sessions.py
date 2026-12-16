"""Record what the ParetoSaddler research branch renders for each session on the Meta-ARE plugin, as the golden
fixture of the V3 prompt/workspace parity test (``test_v3_paretosaddler_sessions_match_research.py``).

Run from the repository root in its own process, pointing at a checkout of the research branch's ``src``:

    python tests/v3/regression/record_paretosaddler_sessions.py /path/to/research/src

The research branch's sources go first on ``sys.path`` here only, so ``autosaddler.v2`` is its V2 engine and Meta-ARE
plugin. The run is ``pareto_meta_are_sessions``'s; nothing calls a model or the benchmark. Re-record only when the
research branch's behaviour is intentionally the new reference.
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path, PurePosixPath


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: record_paretosaddler_sessions.py RESEARCH_SRC_DIR")
    research_src = Path(sys.argv[1]).resolve()
    if not (research_src / "autosaddler" / "v2" / "plugins" / "meta_are" / "pareto").is_dir():
        raise SystemExit(f"{research_src} is not the research branch's src directory")
    sys.path.insert(0, str(research_src))
    sys.path.insert(1, str(Path(__file__).parent))
    for name in [name for name in sys.modules if name == "autosaddler" or name.startswith("autosaddler.")]:
        del sys.modules[name]

    import pareto_meta_are_sessions as sessions

    from autosaddler.v2.core.engine import AutoSaddlerEngine

    m = sessions.Modules.load("v2")
    if not Path(m.prompt_pack.__file__).resolve().is_relative_to(research_src):
        raise SystemExit("The imported Meta-ARE plugin is not the research branch's")
    p = m.policies
    with tempfile.TemporaryDirectory() as directory:
        run = sessions.build(m, Path(directory))
        scenario = replace(
            run.scenario,
            evaluator=m.evaluator.MetaAREEvaluator(**run.evaluator_options, task_agent_pricing=sessions.PRICING),
            evidence_builder=m.evidence.MetaAREEvidenceBuilder(store=run.store, repetitions=sessions.REPETITIONS),
            prompt_pack=m.prompt_pack.MetaAREPromptPack(
                store=run.store,
                writable_paths=tuple(PurePosixPath(path) for path in sessions.WRITABLE_PATHS),
                capability_phase_iterations=sessions.CAPABILITY_PHASE_ITERATIONS,
            ),
        )
        policies = p.PolicyBundle(
            task_selection=p.FixedTaskSelectionPolicy(batch_size=2),
            acceptance=p.ParetoAcceptance(m.domain.ParetoScreenParameters(repetitions=sessions.REPETITIONS)),
            development=p.FullOnAcceptDevelopment(),
            ranking=p.ParetoDevelopmentRanking(sessions.REPETITIONS),
            budget=p.BudgetPolicy(max_rollouts=1_000, max_iterations=sessions.MAX_ITERATIONS),
        )
        engine = AutoSaddlerEngine(
            store=run.store, scenario=scenario, provider=run.provider, policies=policies, final_selection="pareto"
        )
        result = engine.run()
        fixture = {
            **sessions.record(run),
            "result": {
                "current_candidate_id": result.current_candidate_id,
                "archive_candidate_ids": list(result.archive_candidate_ids),
                "iterations": result.iterations,
            },
            # The research branch's Pareto system invariants, to check V3's single documented edit of them.
            "research_optimizer_invariants": (
                research_src / "autosaddler/v2/prompting/methodology/pareto/system/optimizer-invariants.md"
            ).read_text(encoding="utf-8"),
        }
    # The event log carries timestamps, so its digest changes on every run; the parity test ignores it.
    for session in fixture["sessions"]:
        files = session["workspace_files"]
        manifest = json.loads(files[".autosaddler/history/manifest.json"])
        manifest.pop("event_snapshot_sha256")
        files[".autosaddler/history/manifest.json"] = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    sessions.FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    sessions.FIXTURE.write_text(json.dumps(fixture, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    kinds = [(session["kind"], session["iteration"]) for session in fixture["sessions"]]
    print(f"{sessions.FIXTURE.name}: sessions={kinds}, runner_calls={len(fixture['runner_calls'])}")


if __name__ == "__main__":
    main()
