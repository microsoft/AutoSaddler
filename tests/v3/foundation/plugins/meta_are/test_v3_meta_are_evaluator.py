from __future__ import annotations

import json
from pathlib import Path

import pytest

from autosaddler.v3.core.domain import Case, sha256_digest

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "baseline_failed"
CANDIDATE_ID = sha256_digest("candidate")


def test_recorded_baseline_normalizes_single_null_run_number_to_zero(tmp_path: Path) -> None:
    from autosaddler.v3.plugins.meta_are.evaluator import MetaAREResultNormalizer

    normalizer = MetaAREResultNormalizer(evaluator_fingerprint="meta-are-test/v1")
    observations = normalizer.normalize(
        raw_results=FIXTURE_ROOT / "output.jsonl",
        hf_trace_dir=FIXTURE_ROOT / "hf",
        lite_trace_dir=FIXTURE_ROOT / "lite",
        candidate_id=CANDIDATE_ID,
        requested_cases=(Case("scenario_universe_29_096dyu", "train", {}),),
        repetitions=1,
        artifact_dir=tmp_path,
    )

    assert len(observations) == 1
    observation = observations[0]
    assert observation.case_id == "scenario_universe_29_096dyu"
    assert observation.repetition == 0
    assert observation.disposition == "task_failure"
    assert observation.score == 0.0
    assert observation.trace is not None
    assert observation.output is not None
    assert observation.metadata["producer_status"] == "failed"
    assert observation.metadata["judge_calls"] == 0
    assert observation.metadata["task_agent_calls"] == 1
    model_usage = observation.metadata["model_usage"]
    assert isinstance(model_usage, list)
    assert model_usage[0]["role"] == "task_agent"
    assert model_usage[0]["input_tokens"] == 12283
    assert model_usage[0]["output_tokens"] == 1062
    assert model_usage[0]["reasoning_tokens"] == 832


def test_normalizer_preserves_repetitions_and_classifies_exceptions_as_invalid(tmp_path: Path) -> None:
    from autosaddler.v3.plugins.meta_are.evaluator import MetaAREResultNormalizer

    raw_results, hf_dir, lite_dir = _write_results(
        tmp_path,
        [
            _row("case-a", run_number=1, status="success", score=1.0),
            _row(
                "case-a",
                run_number=2,
                status="failed",
                score=0.0,
                has_exception=True,
            ),
        ],
    )
    observations = MetaAREResultNormalizer(evaluator_fingerprint="meta-are-test/v1").normalize(
        raw_results=raw_results,
        hf_trace_dir=hf_dir,
        lite_trace_dir=lite_dir,
        candidate_id=CANDIDATE_ID,
        requested_cases=(Case("case-a", "train", {}),),
        repetitions=2,
        artifact_dir=tmp_path / "normalized",
    )

    assert [item.repetition for item in observations] == [0, 1]
    assert [item.disposition for item in observations] == ["success", "execution_error"]
    assert [item.score for item in observations] == [1.0, None]
    assert observations[0].metadata["task_agent_calls"] == 1
    assert observations[0].metadata["judge_calls"] == 1
    assert [item["role"] for item in observations[0].metadata["model_usage"]] == ["task_agent", "judge"]


def test_normalizer_scores_scenario_timeout_as_task_failure(tmp_path: Path) -> None:
    from autosaddler.v3.plugins.meta_are.evaluator import MetaAREResultNormalizer

    row = _row(
        "case-a",
        run_number=None,
        status="failed",
        score=0.0,
        has_exception=True,
    )
    metadata = row["metadata"]
    assert isinstance(metadata, dict)
    metadata["exception_type"] = "ScenarioTimeoutError"
    raw_results, hf_dir, lite_dir = _write_results(tmp_path, [row])
    for path in (*hf_dir.iterdir(), *lite_dir.iterdir()):
        path.unlink()

    observations = MetaAREResultNormalizer(evaluator_fingerprint="meta-are-test/v1").normalize(
        raw_results=raw_results,
        hf_trace_dir=hf_dir,
        lite_trace_dir=lite_dir,
        candidate_id=CANDIDATE_ID,
        requested_cases=(Case("case-a", "train", {}),),
        repetitions=1,
        artifact_dir=tmp_path / "normalized",
    )

    assert len(observations) == 1
    assert observations[0].disposition == "task_failure"
    assert observations[0].score == 0.0
    assert observations[0].is_valid is True
    assert observations[0].trace is None


@pytest.mark.parametrize("mutation", ["duplicate", "unexpected", "missing"])
def test_normalizer_rejects_inexact_requested_coverage(tmp_path: Path, mutation: str) -> None:
    from autosaddler.v3.plugins.meta_are.evaluator import MetaAREResultNormalizer

    rows = [_row("case-a", run_number=None, status="success", score=1.0)]
    if mutation == "duplicate":
        rows.append(dict(rows[0]))
    elif mutation == "unexpected":
        rows.append(_row("case-b", run_number=None, status="success", score=1.0))
    elif mutation == "missing":
        rows.clear()
    raw_results, hf_dir, lite_dir = _write_results(tmp_path, rows)

    with pytest.raises(ValueError, match="coverage|duplicate|unexpected|missing"):
        MetaAREResultNormalizer(evaluator_fingerprint="meta-are-test/v1").normalize(
            raw_results=raw_results,
            hf_trace_dir=hf_dir,
            lite_trace_dir=lite_dir,
            candidate_id=CANDIDATE_ID,
            requested_cases=(Case("case-a", "train", {}),),
            repetitions=1,
            artifact_dir=tmp_path / "normalized",
        )


def test_normalizer_rejects_malformed_json_and_non_finite_scores(tmp_path: Path) -> None:
    from autosaddler.v3.plugins.meta_are.evaluator import MetaAREResultNormalizer

    raw_results = tmp_path / "output.jsonl"
    raw_results.write_text("not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON|json"):
        MetaAREResultNormalizer(evaluator_fingerprint="meta-are-test/v1").normalize(
            raw_results=raw_results,
            hf_trace_dir=tmp_path,
            lite_trace_dir=tmp_path,
            candidate_id=CANDIDATE_ID,
            requested_cases=(Case("case-a", "train", {}),),
            repetitions=1,
            artifact_dir=tmp_path / "normalized",
        )

    raw_results.write_text(
        json.dumps(_row("case-a", run_number=None, status="success", score=float("nan"))) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite|score"):
        MetaAREResultNormalizer(evaluator_fingerprint="meta-are-test/v1").normalize(
            raw_results=raw_results,
            hf_trace_dir=tmp_path,
            lite_trace_dir=tmp_path,
            candidate_id=CANDIDATE_ID,
            requested_cases=(Case("case-a", "train", {}),),
            repetitions=1,
            artifact_dir=tmp_path / "normalized-2",
        )


def _row(
    case_id: str,
    *,
    run_number: int | None,
    status: str,
    score: float,
    has_exception: bool = False,
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "scenario_id": case_id,
        "status": status,
        "has_exception": has_exception,
        "rationale": "fixture rationale",
    }
    if run_number is not None:
        metadata["run_number"] = run_number
    return {
        "task_id": case_id,
        "trace_id": f"/producer/{case_id}-{run_number}.json",
        "score": score,
        "metadata": metadata,
    }


def _write_results(
    root: Path,
    rows: list[dict[str, object]],
) -> tuple[Path, Path, Path]:
    raw_results = root / "output.jsonl"
    raw_results.write_text(
        "".join(json.dumps(row, allow_nan=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    hf_dir = root / "hf"
    lite_dir = root / "lite"
    hf_dir.mkdir()
    lite_dir.mkdir()
    for index, row in enumerate(rows):
        metadata = row["metadata"]
        assert isinstance(metadata, dict)
        case_id = str(metadata["scenario_id"])
        run_number = metadata.get("run_number")
        trace_name = f"trace-{index}.json"
        (hf_dir / trace_name).write_text(
            json.dumps(
                {
                    "version": "are_simulation_v1",
                    "judge_llm_usage_stats": {
                        "total_llm_calls": 1,
                        "prompt_tokens": [7],
                        "completion_tokens": [3],
                        "total_tokens": [10],
                        "reasoning_tokens": [1],
                        "completion_duration": [0.2],
                    },
                    "metadata": {
                        "definition": {
                            "scenario_id": case_id,
                            "run_number": run_number,
                            "has_exception": metadata["has_exception"],
                        },
                        "simulation": {"model_id": "task-model"},
                        "annotation": {"validation_decision": "Valid"},
                        "runner_config": {
                            "judge_engine_config": {
                                "model_name": "judge-model",
                                "provider": "azure",
                            }
                        },
                    },
                    "events": [],
                    "completed_events": [],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (lite_dir / trace_name).write_text(
            json.dumps(
                {
                    "scenario_id": case_id,
                    "validation_rationale": metadata["rationale"],
                    "per_agent_interaction_histories": {},
                    "model_id": "task-model",
                    "per_agent_llm_usage_stats": {
                        "default": {
                            "total_llm_calls": 1,
                            "prompt_tokens": [8],
                            "completion_tokens": [2],
                            "total_tokens": [10],
                            "reasoning_tokens": [0],
                            "completion_duration": [0.1],
                        }
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
    return raw_results, hf_dir, lite_dir


def _normalize(
    tmp_path: Path, rows, *, cached: list[int | None] | None, drop_traces: bool = False, stats=None, **options
):
    from autosaddler.v3.plugins.meta_are.evaluator import MetaAREResultNormalizer

    tmp_path.mkdir(parents=True)
    raw_results, hf_dir, lite_dir = _write_results(tmp_path, rows)
    for path in lite_dir.iterdir():
        value = json.loads(path.read_text())
        value["per_agent_llm_usage_stats"]["default"].update(stats or {})
        if cached is not None:
            value["per_agent_llm_usage_stats"]["default"]["cached_input_tokens"] = cached
        path.write_text(json.dumps(value) + "\n")
    if drop_traces:
        for path in (*hf_dir.iterdir(), *lite_dir.iterdir()):
            path.unlink()
    return MetaAREResultNormalizer(evaluator_fingerprint="meta-are-test/v1", **options).normalize(
        raw_results=raw_results,
        hf_trace_dir=hf_dir,
        lite_trace_dir=lite_dir,
        candidate_id=CANDIDATE_ID,
        requested_cases=(Case("case-a", "train", {}),),
        repetitions=1,
        artifact_dir=tmp_path / "normalized",
    )


def test_usage_records_carry_cached_input_and_are_incomplete_without_it(tmp_path: Path) -> None:
    row = _row("case-a", run_number=1, status="success", score=1.0)
    with_cache = _normalize(tmp_path / "cached", [row], cached=[3])[0].metadata["model_usage"][0]
    assert (with_cache["input_tokens"], with_cache["cached_input_tokens"], with_cache["uncached_input_tokens"]) == (
        8,
        3,
        5,
    )
    assert with_cache["usage_incomplete"] is False
    without = _normalize(tmp_path / "uncached", [row], cached=None)[0].metadata["model_usage"][0]
    assert without["cached_input_tokens"] is None and without["usage_incomplete"] is True


def test_a_call_without_a_cached_input_count_is_incomplete_usage(tmp_path: Path) -> None:
    """Meta-ARE records None for a call whose provider reported no cached-input count."""
    row = _row("case-a", run_number=1, status="success", score=1.0)
    two_calls = {
        "total_llm_calls": 2,
        "prompt_tokens": [8, 6],
        "completion_tokens": [2, 1],
        "total_tokens": [10, 7],
        "reasoning_tokens": [0, 0],
        "completion_duration": [0.1, 0.1],
    }
    observation = _normalize(tmp_path / "run", [row], cached=[3, None], stats=two_calls)[0]
    first, second = observation.metadata["model_usage"][:2]
    assert (first["cached_input_tokens"], first["uncached_input_tokens"], first["usage_incomplete"]) == (3, 5, False)
    assert (second["input_tokens"], second["cached_input_tokens"], second["uncached_input_tokens"]) == (6, None, None)
    assert second["usage_incomplete"] is True
    assert observation.disposition == "success"


@pytest.mark.parametrize("cached", [[-1], ["3"], [True]])
def test_a_malformed_cached_input_count_is_rejected(tmp_path: Path, cached) -> None:
    row = _row("case-a", run_number=1, status="success", score=1.0)
    with pytest.raises(TypeError, match="cached_input_tokens values must be nonnegative numbers"):
        _normalize(tmp_path / "run", [row], cached=cached)


@pytest.mark.parametrize("duration", [float("nan"), float("inf")])
def test_a_call_duration_that_is_not_finite_is_rejected(tmp_path: Path, duration: float) -> None:
    row = _row("case-a", run_number=1, status="success", score=1.0)
    one_call = {
        "total_llm_calls": 1,
        "prompt_tokens": [8],
        "completion_tokens": [2],
        "total_tokens": [10],
        "reasoning_tokens": [0],
        "completion_duration": [duration],
    }
    with pytest.raises(TypeError, match="completion_duration values must be nonnegative numbers"):
        _normalize(tmp_path / "run", [row], cached=[3], stats=one_call)


def test_a_call_without_a_prompt_count_is_malformed(tmp_path: Path) -> None:
    """The pinned Meta-ARE always records a number for a call's prompt and completion counts."""
    row = _row("case-a", run_number=1, status="success", score=1.0)
    one_call = {
        "total_llm_calls": 1,
        "prompt_tokens": [None],
        "completion_tokens": [2],
        "total_tokens": [10],
        "reasoning_tokens": [0],
        "completion_duration": [0.1],
    }
    with pytest.raises(TypeError, match="prompt_tokens values must be nonnegative numbers"):
        _normalize(tmp_path / "run", [row], cached=[3], stats=one_call)


def test_usage_observed_for_an_attempt_carries_the_cached_input_count() -> None:
    from autosaddler.v3.plugins.meta_are.evaluator import _usage_from_record

    record = {"input_tokens": 8, "cached_input_tokens": 3, "output_tokens": 2, "role": "task_agent"}
    assert _usage_from_record(record).cached_input_tokens == 3
    assert _usage_from_record({**record, "cached_input_tokens": None}).cached_input_tokens == 0


def _timeout_row():
    row = _row("case-a", run_number=None, status="failed", score=0.0, has_exception=True)
    row["metadata"]["exception_type"] = "ScenarioTimeoutError"  # type: ignore[index]
    return row


def test_timeout_without_complete_usage_can_be_an_execution_error(tmp_path: Path) -> None:
    unaccounted = _normalize(
        tmp_path / "unaccounted",
        [_timeout_row()],
        cached=None,
        drop_traces=True,
        timeout_without_complete_usage="execution_error",
    )[0]
    assert unaccounted.disposition == "execution_error" and unaccounted.score is None
    incomplete = _normalize(
        tmp_path / "incomplete", [_timeout_row()], cached=None, timeout_without_complete_usage="execution_error"
    )[0]
    assert incomplete.disposition == "execution_error"
    accounted = _normalize(
        tmp_path / "accounted", [_timeout_row()], cached=[0], timeout_without_complete_usage="execution_error"
    )[0]
    assert accounted.disposition == "task_failure" and accounted.score == 0.0
    default = _normalize(tmp_path / "default", [_timeout_row()], cached=None, drop_traces=True)[0]
    assert default.disposition == "task_failure"
