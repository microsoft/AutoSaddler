"""Deterministic ParetoSaddler scenarios shared by the research-branch golden recorder and the V3 regression test.

Like ``scenarios``, each scenario is built against one namespace. Only ``record_paretosaddler_golden.py`` builds
the ``v2`` side, with the research branch's sources first on ``sys.path``; the V3 test builds ``v3`` only and
never imports V2.

Every scenario uses a priced fake evaluator: each attempt records task-agent model usage (``input_tokens`` only)
and an observation whose ``cost.currency_amount`` equals that usage priced at 1 USD per token. The research engine
reads the currency amount; the V3 recipe prices the recorded usage with ``PRICING``. Both see the same numbers.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from scenarios import Modules, ScenarioRun, ScenarioSpec, _base, _settings, _with_response

GOLDEN_DIR = Path(__file__).parent / "golden_paretosaddler"

# 1 USD per task-agent token, so an integer token count is an exact cost.
PRICING = {
    "input_usd_per_million": 1_000_000.0,
    "cached_input_usd_per_million": 1_000_000.0,
    "output_usd_per_million": 0.0,
}

# (score, tokens) for a candidate's instruction text; a callable receives (case_id, repetition, split).
Objective = tuple[float, int] | Callable[[str, int, str], tuple[float, int]]


class PricedEvaluator:
    """The fake evaluator's protocol with scripted per-run objectives and recorded task-agent usage."""

    def __init__(self, m: Modules, *, harness_space, ledger, objectives: Mapping[str, Objective]) -> None:
        self.m = m
        self.harness_space = harness_space
        self.ledger = ledger
        self.objectives = dict(objectives)
        self.fingerprint = "pareto-fixture/v1"

    async def evaluate(self, candidate, cases, context):
        domain, models = self.m.domain, self.m.models
        materialized = self.harness_space.materialize(candidate, "evaluate")
        try:
            instruction = json.loads((materialized.root / "candidate.json").read_text(encoding="utf-8"))["instruction"]
        finally:
            materialized.release()
        objective = self.objectives[instruction]
        observations = []
        for case in cases:
            for repetition in range(context.repetitions):
                cached = context.attempt_sink.completed(
                    candidate_id=candidate.candidate_id, case_id=case.case_id, repetition=repetition
                )
                if cached is not None:
                    observations.append(cached)
                    continue
                attempt_id, attempt_number = context.attempt_sink.start(
                    candidate_id=candidate.candidate_id, case_id=case.case_id, repetition=repetition
                )
                self.ledger.record(
                    "rollout",
                    domain.canonical_json(
                        {
                            "operation_id": context.operation_id,
                            "candidate_id": candidate.candidate_id,
                            "case_id": case.case_id,
                            "repetition": repetition,
                        }
                    ),
                )
                score, tokens = objective(case.case_id, repetition, case.split) if callable(objective) else objective
                context.attempt_sink.observe_usage(
                    attempt_id, models.Usage(input_tokens=tokens, model="fake-task-agent", role="task_agent")
                )
                cost = domain.Cost(rollouts=1, currency_amount=float(tokens))
                observation = domain.Observation.create(
                    candidate_id=candidate.candidate_id,
                    case_id=case.case_id,
                    split=case.split,
                    repetition=repetition,
                    disposition="success",
                    score=score,
                    evaluator_fingerprint=self.fingerprint,
                    attempts=attempt_number,
                    cost=cost,
                    metadata={"evaluator": self.fingerprint},
                )
                context.attempt_sink.complete(attempt_id, observation, cost)
                observations.append(observation)
        evaluation_id = domain.sha256_digest(context.operation_id)
        prefix = {"train": "evaluations", "development": "quarantine/dev", "test": "post_optimization/test"}
        return domain.Evaluation(
            evaluation_id=evaluation_id,
            candidate_id=candidate.candidate_id,
            split=context.split,
            purpose=context.purpose,
            iteration=context.iteration,
            requested_case_ids=tuple(case.case_id for case in cases),
            observations=tuple(observations),
            artifact_dir=domain.ArtifactRef(
                uri=f"{prefix[context.split]}/{evaluation_id.removeprefix('sha256:')}", kind="evaluation-directory"
            ),
        )


def _scripted_prompt_pack(m: Modules, patches: tuple[str, ...]):
    """The fake prompt pack; iteration N's patch writes ``patches[N]``."""

    class ScriptedPromptPack:
        def session(self, kind, context):
            text = patches[context["iteration"]]
            return m.fake_plugin.FakePromptPack(target_component="instruction", improved_text=text).session(
                kind, context
            )

    return ScriptedPromptPack()


def _pareto(
    m: Modules,
    run_dir: Path,
    run_id: str,
    hook,
    *,
    objectives: Mapping[str, Objective],
    patches: tuple[str, ...] = ("improved",),
    repetitions: int = 2,
    screen: Mapping[str, Any] | None = None,
    final_selection: str = "score",
    train=("train-a", "train-b"),
    dev=("dev-a", "dev-b"),
    batch_size: int = 2,
    **policy_options,
) -> ScenarioRun:
    screen = dict(screen or {})
    run = _base(
        m, run_dir, run_id, hook, settings=_settings(m, train=train, dev=dev), batch_size=batch_size, **policy_options
    )
    evaluator = PricedEvaluator(m, harness_space=run.scenario.harness_space, ledger=run.ledger, objectives=objectives)
    run.scenario = replace(
        run.scenario,
        evaluator=evaluator,
        evaluation_repetitions=repetitions,
        prompt_pack=_scripted_prompt_pack(m, patches),
    )
    # The research engine turns Pareto on through its policies; V3 reads the same settings from engine_options.
    if hasattr(m.policies, "ParetoAcceptance"):
        parameters = m.domain.ParetoScreenParameters(repetitions=repetitions, **screen)
        run.policies = replace(
            run.policies,
            acceptance=m.policies.ParetoAcceptance(parameters),
            ranking=m.policies.ParetoDevelopmentRanking(repetitions),
        )
    run.engine_options = {"final_selection": final_selection, "pareto_screen": screen}
    return run


# --- scenarios -------------------------------------------------------------------------------------------------

# Seed: perfect and expensive. "improved": slightly less accurate, half the cost (a trade-off the screen promotes).
_TRADE_OFF = {"baseline": (1.0, 4), "improved": (0.95, 2)}


def screen_accept_cost_only(m, run_dir, hook):
    """Same accuracy at half the cost: promoted, and it dominates the seed. Every task passes, and the run goes on."""
    return _pareto(m, run_dir, "pareto-cost-only", hook, objectives={"baseline": (1.0, 4), "improved": (1.0, 2)})


def screen_reject_unsafe(m, run_dir, hook):
    """Much cheaper but far less accurate: not safe, so declined."""
    return _pareto(m, run_dir, "pareto-unsafe", hook, objectives={"baseline": (1.0, 4), "improved": (0.5, 1)})


def screen_reject_not_promising(m, run_dir, hook):
    """Same accuracy at a higher cost: not promising, so declined."""
    return _pareto(m, run_dir, "pareto-not-promising", hook, objectives={"baseline": (1.0, 2), "improved": (1.0, 3)})


def _noisy_child(case_id: str, repetition: int, split: str) -> tuple[float, int]:
    # Varies by repetition, so the bootstrap's joint support is a fraction that pins its random-number use.
    score = (1.0, 0.0, 1.0)[repetition] if case_id.endswith("a") else (1.0, 1.0, 0.0)[repetition]
    return score, (2, 5, 3)[repetition]


def screen_joint_support_fraction(m, run_dir, hook):
    """Three repetitions with mixed outcomes: the decision rests on a fractional joint support."""
    return _pareto(
        m,
        run_dir,
        "pareto-joint-support",
        hook,
        objectives={"baseline": (1.0, 4), "improved": _noisy_child},
        repetitions=3,
        screen={"draws": 4000, "rng_seed": 7, "max_accuracy_drop": 0.4, "joint_support_threshold": 0.5},
    )


def screen_joint_support_below(m, run_dir, hook):
    """The same mixed repetitions against a higher threshold: declined on a fractional joint support."""
    return _pareto(
        m,
        run_dir,
        "pareto-joint-support-below",
        hook,
        objectives={"baseline": (1.0, 4), "improved": _noisy_child},
        repetitions=3,
        screen={"draws": 4000, "rng_seed": 7, "max_accuracy_drop": 0.4, "joint_support_threshold": 0.7},
    )


def _trade_off_then_dominating(m, run_dir, hook, run_id="pareto-two-iterations", **options):
    return _pareto(
        m,
        run_dir,
        run_id,
        hook,
        objectives={**_TRADE_OFF, "next": (1.0, 1)},
        patches=("improved", "next"),
        train=("train-a", "train-b", "train-c", "train-d"),
        max_iterations=2,
        **options,
    )


def preparation_and_domination(m, run_dir, hook):
    """Iteration 0 adds a trade-off to the archive; iteration 1 prepares the current, citing the seed as a donor,
    and its child dominates both archive members."""
    run = _trade_off_then_dominating(m, run_dir, hook)
    delegate = run.scenario.prompt_pack

    class DonorCitingPromptPack:
        def session(self, kind, context):
            spec = delegate.session(kind, context)
            if "fixed_current_candidate_id" not in context:
                return spec
            response = json.loads(spec.workspace_files[".autosaddler/fake_response.json"])
            return _with_response(
                m,
                spec,
                {**response, "donor_candidate_ids": list(context["donor_candidate_ids"]), "rationale": "Keep it."},
            )

    run.scenario = replace(run.scenario, prompt_pack=DonorCitingPromptPack())
    return run


def preparation_retries_exhausted(m, run_dir, hook):
    """Every preparation session fails: the current candidate is used unchanged."""
    run = _trade_off_then_dominating(m, run_dir, hook, run_id="pareto-preparation-failure")
    delegate = run.provider

    class FailPreparationProvider:
        async def run(self, request):
            if "fixed_current_candidate_id" in request.spec.workspace_files.get("session_context.json", ""):
                return m.models.SessionResult(
                    status="failed",
                    structured_output=None,
                    raw_response="",
                    tool_calls=(),
                    usage=(),
                    cost=m.domain.Cost(sessions=1),
                    error="persistent preparation failure",
                )
            return await delegate.run(request)

    run.provider = FailPreparationProvider()
    return run


def duplicate_content(m, run_dir, hook):
    """Iteration 1's patch recreates the seed's content: the seed keeps its age and is not re-evaluated on the
    development set; iteration 2 starts from the same current."""
    return _pareto(
        m,
        run_dir,
        "pareto-duplicate-content",
        hook,
        objectives={"baseline": (1.0, 4), "improved": (0.95, 2), "next": (1.0, 1)},
        patches=("improved", "baseline", "next"),
        train=("train-a", "train-b", "train-c", "train-d", "train-e", "train-f"),
        max_iterations=3,
    )


def _final(preference: str):
    def build(m, run_dir, hook):
        return _pareto(
            m, run_dir, f"pareto-final-{preference}", hook, objectives=_TRADE_OFF, final_selection=preference
        )

    return build


def _resume(m, run_dir, hook):
    return _trade_off_then_dominating(m, run_dir, hook, run_id="pareto-resume")


SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        "screen_accept_cost_only", "Same accuracy at half the cost: promoted and dominating.", screen_accept_cost_only
    ),
    ScenarioSpec("screen_reject_unsafe", "Cheaper but unsafe: declined.", screen_reject_unsafe),
    ScenarioSpec("screen_reject_not_promising", "Same accuracy, higher cost: declined.", screen_reject_not_promising),
    ScenarioSpec(
        "screen_joint_support_fraction",
        "Mixed repetitions; the decision rests on a fractional joint support.",
        screen_joint_support_fraction,
    ),
    ScenarioSpec(
        "screen_joint_support_below",
        "The same mixed repetitions with a higher threshold: declined.",
        screen_joint_support_below,
    ),
    ScenarioSpec(
        "preparation_and_domination",
        "A trade-off joins the archive; preparation with donors; a dominating child replaces the archive.",
        preparation_and_domination,
    ),
    ScenarioSpec(
        "preparation_retries_exhausted",
        "Preparation fails every retry; the current is used unchanged.",
        preparation_retries_exhausted,
    ),
    ScenarioSpec(
        "duplicate_content",
        "A patch recreates the seed's content; its development evaluation is reused.",
        duplicate_content,
    ),
    ScenarioSpec("final_selection_score", "Final selection by development score.", _final("score")),
    ScenarioSpec("final_selection_cost", "Final selection by development cost.", _final("cost")),
    ScenarioSpec("final_selection_pareto", "Final result is the archive; current is reported.", _final("pareto")),
    ScenarioSpec("resume_after_t30", "Crash after transition 30, then resume.", _resume, 30),
    ScenarioSpec("resume_after_t70", "Crash after transition 70, then resume.", _resume, 70),
    ScenarioSpec("resume_after_t110", "Crash after transition 110, then resume.", _resume, 110),
)

SCENARIOS_BY_NAME = {spec.name: spec for spec in SCENARIOS}
