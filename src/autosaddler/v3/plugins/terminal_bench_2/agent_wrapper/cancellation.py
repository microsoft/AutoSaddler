"""Re-deliver an agent timeout that the model client swallowed.

Harbor bounds the agent with ``asyncio.wait_for(agent.run(...), timeout)``, which cancels the agent task once. litellm's
Azure client converts that ``CancelledError`` into an ordinary ``AzureOpenAIError`` and Terminus-2 retries the call, so
a deadline that falls during a model call is lost and the agent keeps running past the task's agent timeout.
``run_cancellable`` runs the agent in an inner task and, once the outer task is cancelled, keeps cancelling the inner
task until it stops, so the timeout surfaces as Harbor's ``AgentTimeoutError`` (an ordinary task failure).

This module runs inside Harbor's Python environment and must import only the standard library.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import TypeVar

T = TypeVar("T")

REDELIVERY_INTERVAL_SEC = 5.0
REDELIVERY_LIMIT_SEC = 300.0


async def run_cancellable(
    awaitable: Awaitable[T],
    *,
    interval: float = REDELIVERY_INTERVAL_SEC,
    limit: float = REDELIVERY_LIMIT_SEC,
) -> T:
    task = asyncio.ensure_future(awaitable)
    try:
        await asyncio.wait({task})
    except asyncio.CancelledError:
        await _cancel_until_done(task, interval=interval, limit=limit)
        raise
    return task.result()


async def _cancel_until_done(task: asyncio.Future, *, interval: float, limit: float) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limit
    try:
        while not task.done() and loop.time() < deadline:
            task.cancel()
            await asyncio.wait({task}, timeout=interval)
    finally:
        if not task.done():
            task.cancel()
        elif not task.cancelled():
            task.exception()  # The outer cancellation wins; mark the inner outcome as retrieved.
