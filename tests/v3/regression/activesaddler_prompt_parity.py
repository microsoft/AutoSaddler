"""What the ActiveSaddler sessions look like on the Meta-ARE plugin, for the research branch and for V3.

The decision goldens (``activesaddler_scenarios.py``) use a fake prompt pack, so they cannot show what the agent is
given. Here the same deterministic scenarios run again, and every session the run asks for is also rendered by a
Meta-ARE prompt pack bound to the same run store ("shadow" rendering): the research branch's ``MetaAREPromptPack``
(which renders the curriculum sessions itself), or V3's Meta-ARE variant for ActiveSaddler (its ``MetaAREPromptPack``
with the method's curriculum prompts and Meta-ARE's curriculum contracts). The run itself is still driven by the fake prompt pack and provider, so both sides reach the same states.

``record_activesaddler_prompt_parity.py`` records the research side as golden fixtures (in a separate process whose
``PYTHONPATH`` starts with the research checkout's ``src``); ``test_v3_activesaddler_prompt_parity.py`` renders the
V3 side and compares. Each builder works against one package namespace ("v2" or "v3"), like ``scenarios.py``; the
namespace-specific Meta-ARE renderer is passed in by the caller.

The scenarios differ from the decision goldens in one way: the training evidence uses the Meta-ARE evidence schema
(``autosaddler-meta-are-evidence/v1``), which the Meta-ARE prompt pack checks.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

from activesaddler_scenarios import _run
from scenarios import Modules, ScenarioSpec

GOLDEN_DIR = Path(__file__).parent / "golden_activesaddler_prompts"
SCHEMA_VERSION = "autosaddler-v3-activesaddler-prompt-parity/v1"
TRAIN = ("train-a", "train-b", "train-c", "train-d")
# The Meta-ARE settings every renderer uses (those of configs/v3/meta_are_activesaddler_*.yaml).
WRITABLE_PATHS = ("are/simulation/agents/default_agent", "hook.json")
EVIDENCE_SCHEMA_VERSION = "autosaddler-meta-are-evidence/v1"
# Keys whose values depend on wall-clock time or the process invocation (as in ``scenarios.py``); the history
# bundle's digest of the raw event log includes them.
VOLATILE_KEYS = frozenset({"wall_seconds", "run_invocation_id", "event_snapshot_sha256"})
_INVOCATION = re.compile(r"(:run:)[0-9a-f]{32}(:)")

# ``render(store, train_case_ids)`` returns ``session(kind, context) -> SessionSpec`` for that run.
RendererFactory = Callable[[Any, Sequence[str]], Callable[[str, Mapping[str, Any]], Any]]


def meta_are_settings(train_case_ids: Sequence[str]) -> dict[str, Any]:
    """Constructor arguments of either side's ``MetaAREPromptPack`` (paths become ``PurePosixPath``)."""
    return {
        "writable_paths": tuple(PurePosixPath(path) for path in WRITABLE_PATHS),
        "capability_phase_iterations": 0,
        "capability_transition_mode": "full_coverage",
        "capability_phase_max_iterations": 0,
        "train_case_ids": tuple(train_case_ids),
    }


# --- the shadow-rendering scenario ----------------------------------------------------------------------------------


class ShadowPromptPack:
    """The scenario's prompt pack, recording what the Meta-ARE renderer makes of every session it is asked for."""

    def __init__(self, inner, render, records: list[dict[str, Any]]) -> None:
        self.inner = inner
        self.render = render
        self.records = records

    def session(self, kind, context):
        self.records.append(render_record(self.render, kind, context))
        return self.inner.session(kind, context)


def meta_are_evidence_builder(m: Modules, store):
    """Training evidence in the Meta-ARE evidence schema: one record per case with its repetitions."""
    d = m.domain

    class MetaAREShapedEvidence:
        def build(self, evaluation):
            if evaluation.split != "train":
                raise ValueError("Optimization evidence may be built from training evaluations only")
            records: dict[str, list[dict[str, Any]]] = {}
            for observation in evaluation.observations:
                records.setdefault(observation.case_id, []).append(
                    {
                        "repetition": observation.repetition,
                        "disposition": observation.disposition,
                        "score": observation.score,
                        "agent_trace": f"Agent interactions of {observation.case_id}.",
                        "judge_rationale": (
                            "Matched." if observation.score == 1.0 else "The required action is missing."
                        ),
                    }
                )
            evidence_id = d.sha256_digest(evaluation.evaluation_id)
            return store.write_json(
                f"evidence/{evidence_id.removeprefix('sha256:')}/evidence.json",
                {
                    "schema_version": EVIDENCE_SCHEMA_VERSION,
                    "evaluation_id": evaluation.evaluation_id,
                    "case_records": [
                        {"case_id": case_id, "repetitions": repetitions} for case_id, repetitions in records.items()
                    ],
                },
                kind="meta-are-training-evidence",
            )

    return MetaAREShapedEvidence()


def _shadowed(spec: ScenarioSpec, m: Modules, run_dir: Path, renderer: RendererFactory):
    run = spec.build(m, run_dir, None)
    renders: list[dict[str, Any]] = []
    render = renderer(run.store, tuple(case.case_id for case in run.scenario.train_cases))
    run.scenario = replace(
        run.scenario,
        prompt_pack=ShadowPromptPack(run.scenario.prompt_pack, render, renders),
        evidence_builder=meta_are_evidence_builder(m, run.store),
    )
    return run, renders


def draw_then_pull(m, run_dir, hook):
    return _run(m, run_dir, "as-prompts-draw-then-pull", hook, max_iterations=3)


def draw_first_epochs(m, run_dir, hook):
    return _run(
        m,
        run_dir,
        "as-prompts-draw-first",
        hook,
        train=("train-a", "train-b", "easy-c", "easy-d"),
        dev=("dev-a",),
        max_iterations=5,
        decision="draw_first",
    )


def all_pass_pull(m, run_dir, hook):
    return _run(m, run_dir, "as-prompts-all-pass-pull", hook, dev=("dev-a",), latest_parent=True)


SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        "draw_then_pull",
        "Draw, extraction, then pulls with decide_arm and score_arms; both patch phases (full_coverage).",
        draw_then_pull,
    ),
    ScenarioSpec(
        "draw_first_epochs",
        "Draws until the pool is exhausted (arm-free easy cases), a pull, then a new draw epoch.",
        draw_first_epochs,
    ),
    ScenarioSpec("all_pass_pull", "A pull on a fixed harness passes every task (no training failures).", all_pass_pull),
)


def execute(spec: ScenarioSpec, ns: str, run_dir: Path, renderer: RendererFactory, run_optimizer) -> dict[str, Any]:
    """Run one scenario and return what the Meta-ARE renderer made of every session the run asked for."""
    run, renders = _shadowed(spec, Modules.load(ns), run_dir, renderer)
    try:
        run_optimizer(run)
        status = "completed"
    except Exception as error:  # noqa: BLE001 - the outcome is part of the record
        status = f"raised {type(error).__name__}"
    return {
        "schema_version": SCHEMA_VERSION,
        "scenario": spec.name,
        "description": spec.description,
        "status": status,
        "renders": renders,
    }


# --- direct renders -------------------------------------------------------------------------------------------------


CURRICULUM = {
    "policy": "activesaddler",
    "prompt_overlay": "failure_pattern_curriculum",
    "batch_size": 2,
    "softmax_temperature": 0.15,
    "min_prob": 0.0,
    "ema_eta": 0.9,
}


def direct_renders(m: Modules, run_dir: Path, renderer: RendererFactory) -> dict[str, Any]:
    """Renders without a run, including the evidence checks (the research branch's own prompt-pack test inputs)."""
    store = m.storage.LocalRunStore(run_dir=run_dir, run_id="prompt-parity")
    store.initialize(
        resolved_config={"schema_version": "autosaddler/regression"},
        resolved_entities={"resolved/component_graph.json": {"scenario": "meta_are"}},
    )
    evidence = {
        name: store.write_json(
            f"evidence/{name}/evidence.json",
            {"schema_version": schema, "case_records": []},
            kind="meta-are-training-evidence",
        )
        for name, schema in (
            ("before", EVIDENCE_SCHEMA_VERSION),
            ("after", EVIDENCE_SCHEMA_VERSION),
            ("foreign", "autosaddler-fake-evidence/v1"),
        )
    }

    def ref(name: str, *, sha256: str | None = None) -> dict[str, Any]:
        artifact = evidence[name]
        return {"uri": artifact.uri, "sha256": sha256 or artifact.sha256}

    parent = m.domain.sha256_digest("parent")
    failures = {
        "pre_patch_failures": [
            {"case_id": "train-a", "train_before_score": 0.0, "train_after_score": 1.0, "status": "fixed"}
        ],
        "post_patch_failures": [
            {"case_id": "train-b", "train_before_score": 1.0, "train_after_score": 0.0, "status": "regressed"}
        ],
        "existing_pattern_ids": [],
    }

    def extraction(before: dict[str, Any] | None, after: dict[str, Any]) -> dict[str, Any]:
        return {
            "iteration": 0,
            "candidate_ids": [parent],
            "train_case_ids": ["train-a", "train-b"],
            "task_selection": {**CURRICULUM, "train_before_evidence": before, "train_after_evidence": after},
            **failures,
        }

    cases: list[tuple[str, str, dict[str, Any]]] = [
        ("extract_patterns", "extract_patterns", extraction(ref("before"), ref("after"))),
        ("extract_patterns_foreign_evidence", "extract_patterns", extraction(ref("foreign"), ref("after"))),
        (
            "extract_patterns_digest_drift",
            "extract_patterns",
            extraction(ref("before", sha256=m.domain.sha256_digest("other")), ref("after")),
        ),
        ("extract_patterns_missing_evidence", "extract_patterns", extraction(None, ref("after"))),
        (
            "score_arms",
            "score_arms",
            {"iteration": 1, "candidate_ids": [parent], "task_selection": {**CURRICULUM, "arm_ids": ["pattern-a"]}},
        ),
        (
            "decide_arm",
            "decide_arm",
            {"iteration": 1, "candidate_ids": [parent], "task_selection": {**CURRICULUM, "arm_ids": ["pattern-a"]}},
        ),
        (
            "evolve",
            "evolve",
            {"iteration": 1, "candidate_ids": [parent], "train_case_ids": [], "task_selection": CURRICULUM},
        ),
        ("evolve_without_overlay", "evolve", {"iteration": 1, "candidate_ids": [parent], "train_case_ids": []}),
        (
            "diagnose_patch",
            "diagnose_patch",
            {
                "iteration": 1,
                "candidate_ids": [parent],
                "train_case_ids": ["train-a"],
                "evidence": ref("before"),
                "task_selection": CURRICULUM,
            },
        ),
        (
            "diagnose_patch_foreign_evidence",
            "diagnose_patch",
            {
                "iteration": 1,
                "candidate_ids": [parent],
                "train_case_ids": ["train-a"],
                "evidence": ref("foreign"),
                "task_selection": CURRICULUM,
            },
        ),
        ("reflect", "reflect", {"iteration": 1, "candidate_ids": [parent], "train_case_ids": ["train-a"]}),
    ]
    render = renderer(store, TRAIN)
    return {
        "schema_version": SCHEMA_VERSION,
        "scenario": "direct",
        "description": "Renders without a run, including the training evidence checks.",
        "renders": [{"case": name, **render_record(render, kind, context)} for name, kind, context in cases],
    }


# --- fixture size: long texts (prompts, skills, files) are stored once ------------------------------------------------


def compact(record: dict[str, Any], *, threshold: int = 200) -> dict[str, Any]:
    """Replace every string longer than ``threshold`` by ``{"$text": <sha256>}`` and keep the texts once."""
    texts: dict[str, str] = {}

    def walk(value: Any) -> Any:
        if isinstance(value, str) and len(value) > threshold:
            digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
            texts[digest] = value
            return {"$text": digest}
        if isinstance(value, Mapping):
            return {key: walk(item) for key, item in value.items()}
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value

    return {**walk(record), "texts": texts}


def expand(record: dict[str, Any]) -> dict[str, Any]:
    texts = record.get("texts", {})

    def walk(value: Any) -> Any:
        if isinstance(value, Mapping):
            if set(value) == {"$text"}:
                return texts[value["$text"]]
            return {key: walk(item) for key, item in value.items()}
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value

    return walk({key: item for key, item in record.items() if key != "texts"})


# --- recording one render -------------------------------------------------------------------------------------------


def render_record(render, kind: str, context: Mapping[str, Any]) -> dict[str, Any]:
    try:
        spec = render(kind, context)
    except Exception as error:  # noqa: BLE001 - a refused session is part of the record
        return {"kind": kind, "iteration": context.get("iteration"), "error": f"{type(error).__name__}: {error}"}
    return {
        "kind": kind,
        "iteration": context.get("iteration"),
        "spec": {
            "kind": spec.kind,
            "system_context": spec.system_context,
            "task_prompt": spec.task_prompt,
            "skills": dict(sorted(spec.skills.items())),
            "output_schema": _plain(spec.output_schema),
            "capabilities": sorted(spec.capabilities),
            "mutation_label": spec.mutation_label,
            "workspace_files": {
                path: normalize_file(path, text) for path, text in sorted(spec.workspace_files.items())
            },
        },
    }


def normalize_file(path: str, text: str) -> Any:
    """JSON files as values without volatile keys, other files as text."""
    if not path.endswith(".json"):
        return text
    return _strip(json.loads(text))


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _strip(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _strip(item) for key, item in value.items() if key not in VOLATILE_KEYS}
    if isinstance(value, list):
        return [_strip(item) for item in value]
    if isinstance(value, str):
        return _INVOCATION.sub(r"\1<invocation>\2", value)
    return value
