"""Task-agent cost of each observation, priced from the model usage the evaluator recorded.

The research branch priced Meta-ARE observations inside the plugin. Here the method prices the usage that any plugin
records for an evaluation attempt (``ModelUsageObserved`` with role ``task_agent``), so the cost objective works
for every benchmark that records usage. The cost of an observation is the usage of the attempt that produced it.

As in the research branch, an observation has a price only when its attempt recorded at least one task-agent call
and every such call is complete (``usage_incomplete`` is false: the plugin reported its prompt, completion and
cached-input counts). Otherwise it has no price, and the run fails: right after the working harness's batch run
(``PricedMinibatchRun``), at the screen for the child's batch run, or at the archive update for a development
evaluation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from autosaddler.v3.core.domain import JsonValue
from autosaddler.v3.core.events import RunEvent

PRICE_KEYS = ("input_usd_per_million", "cached_input_usd_per_million", "output_usd_per_million")


@dataclass(frozen=True, slots=True)
class Pricing:
    """USD per million task-agent tokens."""

    input_usd_per_million: float
    cached_input_usd_per_million: float
    output_usd_per_million: float

    def __post_init__(self) -> None:
        for name in PRICE_KEYS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Pareto pricing {name} must be a finite nonnegative number")
        # With every rate zero no observation has a positive cost, and the archive update after the seed's
        # development evaluation would fail the run.
        if not any(getattr(self, name) > 0 for name in PRICE_KEYS):
            raise ValueError(f"Pareto pricing needs at least one positive rate among {list(PRICE_KEYS)}")

    @classmethod
    def from_mapping(cls, value: object) -> "Pricing":
        if not isinstance(value, Mapping) or set(value) != set(PRICE_KEYS):
            raise ValueError(f"optimization.objective.settings.pricing requires exactly {list(PRICE_KEYS)}")
        return cls(**{name: value[name] for name in PRICE_KEYS})

    def price(self, usage: Mapping[str, JsonValue]) -> float:
        """The price of one complete usage record."""
        output_tokens = _tokens(usage, "output_tokens")
        return (
            uncached_input_tokens(usage) * self.input_usd_per_million
            + _tokens(usage, "cached_input_tokens") * self.cached_input_usd_per_million
            + output_tokens * self.output_usd_per_million
        ) / 1_000_000


def observation_costs(
    events: Sequence[RunEvent],
    evaluation_operation_id: str,
    pricing: Pricing,
) -> dict[tuple[str, int], float]:
    """Cost per (case_id, repetition) of one evaluation: the priced task-agent usage of the attempt that completed
    each observation (the last completed attempt for that key). Observations without complete usage are left out."""
    return {
        key: math.fsum(pricing.price(usage) for usage in usages)
        for key, usages in observation_usage(events, evaluation_operation_id).items()
        if _complete(usages)
    }


def observation_usage(
    events: Sequence[RunEvent], evaluation_operation_id: str
) -> dict[tuple[str, int], list[Mapping[str, JsonValue]]]:
    """The task-agent usage records of the attempt that completed each observation of one evaluation."""
    completing: dict[tuple[str, int], str] = {}
    for event in events:
        if event.event_type != "EvaluationAttemptCompleted":
            continue
        payload = event.payload
        if payload.get("evaluation_operation_id") != evaluation_operation_id:
            continue
        case_id, repetition = payload.get("case_id"), payload.get("repetition")
        if isinstance(case_id, str) and isinstance(repetition, int):
            completing[(case_id, repetition)] = event.operation_id
    usage_by_attempt: dict[str, list[Mapping[str, JsonValue]]] = {}
    attempts = set(completing.values())
    for event in events:
        if event.event_type != "ModelUsageObserved":
            continue
        attempt_id = event.payload.get("attempt_operation_id")
        usage = event.payload.get("usage")
        if attempt_id in attempts and isinstance(usage, Mapping) and usage.get("role") == "task_agent":
            usage_by_attempt.setdefault(str(attempt_id), []).append(usage)
    return {key: usage_by_attempt.get(attempt_id, []) for key, attempt_id in completing.items()}


def cost_record(usages: Sequence[Mapping[str, JsonValue]], pricing: Pricing) -> dict[str, JsonValue]:
    """An observation's cost as the research branch recorded it (its ``Cost`` with the input breakdown): one
    rollout, and with complete usage the task-agent token counts and their price; otherwise no tokens and no price."""
    if not _complete(usages):
        return {
            "rollouts": 1,
            "sessions": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "wall_seconds": 0.0,
            "currency_amount": None,
            "cached_input_tokens": None,
            "uncached_input_tokens": None,
        }
    input_tokens = sum(_tokens(usage, "input_tokens") for usage in usages)
    cached_input_tokens = sum(_tokens(usage, "cached_input_tokens") for usage in usages)
    # The input the rates price as uncached, counted as ``Pricing.price`` counts it.
    uncached = sum(uncached_input_tokens(usage) for usage in usages)
    return {
        "rollouts": 1,
        "sessions": 0,
        "input_tokens": input_tokens,
        "output_tokens": sum(_tokens(usage, "output_tokens") for usage in usages),
        "wall_seconds": 0.0,
        "currency_amount": math.fsum(pricing.price(usage) for usage in usages),
        "cached_input_tokens": cached_input_tokens,
        "uncached_input_tokens": uncached,
    }


def uncached_input_tokens(usage: Mapping[str, JsonValue]) -> int:
    """The uncached input of one usage record: its ``uncached_input_tokens`` when recorded, otherwise its input
    tokens less its cached input tokens."""
    uncached = _tokens(usage, "input_tokens") - _tokens(usage, "cached_input_tokens")
    if uncached < 0:
        raise ValueError("Model usage cached_input_tokens cannot exceed input_tokens")
    if usage.get("uncached_input_tokens") is not None:
        return _tokens(usage, "uncached_input_tokens")
    return uncached


def _complete(usages: Sequence[Mapping[str, JsonValue]]) -> bool:
    return bool(usages) and all(usage.get("usage_incomplete") is not True for usage in usages)


def _tokens(usage: Mapping[str, JsonValue], key: str) -> int:
    value = usage.get(key, 0)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TypeError(f"Model usage {key} must be a nonnegative integer")
    return value
