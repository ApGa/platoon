"""Evaluation rollouts share training's ``PermitPool`` (``train.max_concurrent_rollouts``) while staying capped at
``eval.max_concurrent_rollouts``, preventing concurrency spikes without deadlocking or leaking permits.

    HF_HUB_OFFLINE=1 python -m pytest tests/train/evaluation/test_eval_shared_permits.py -q
"""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from platoon.train.dispatch.permits import PermitPool, _Rows  # noqa: E402
from platoon.train.evaluation.loop import eval_worker  # noqa: E402
from platoon.utils.stats_tracker import StatsTracker  # noqa: E402


class _TrackingWorkflow:
    def __init__(self, group_size: int, delay: float, *, fail: bool = False) -> None:
        self.group_size = group_size
        self.delay = delay
        self.fail = fail
        self.in_flight = 0
        self.peak = 0
        self.on_start = None
        self.on_end = None

    async def solve_group(self, data: dict) -> list:
        self.in_flight += self.group_size
        self.peak = max(self.peak, self.in_flight)
        if self.on_start is not None:
            self.on_start(self.group_size)
        try:
            await asyncio.sleep(self.delay)
            if self.fail:
                raise RuntimeError("boom")
            return []
        finally:
            self.in_flight -= self.group_size
            if self.on_end is not None:
                self.on_end(self.group_size)


def _make_state() -> SimpleNamespace:
    return SimpleNamespace(shutdown_event=asyncio.Event(), watchdog=None)


def _make_rows(eval_cap: int, group_size: int) -> _Rows:
    return _Rows(
        entries=(),
        column="task",
        group_sizes={},
        group_size=group_size,
        permits=PermitPool(eval_cap),
    )


@pytest.mark.asyncio
async def test_eval_and_train_share_permit_pool_without_spiking_or_deadlocking():
    train_cap = 8
    eval_cap = 4
    shared_pool = PermitPool(train_cap)

    train_in_flight = 0
    eval_in_flight = 0
    peak_total = 0
    peak_eval = 0

    def note_eval_start(n: int) -> None:
        nonlocal eval_in_flight, peak_eval, peak_total
        eval_in_flight += n
        peak_eval = max(peak_eval, eval_in_flight)
        peak_total = max(peak_total, train_in_flight + eval_in_flight)

    def note_eval_end(n: int) -> None:
        nonlocal eval_in_flight
        eval_in_flight -= n

    eval_wf = _TrackingWorkflow(group_size=2, delay=0.015)
    eval_wf.on_start = note_eval_start
    eval_wf.on_end = note_eval_end

    state = _make_state()
    rows = _make_rows(eval_cap=eval_cap, group_size=2)
    row_q: asyncio.Queue[dict] = asyncio.Queue()
    out_q: asyncio.Queue = asyncio.Queue()
    num_eval = 10
    for i in range(num_eval):
        row_q.put_nowait({"task_id": f"eval-{i}"})

    async def train_driver() -> None:
        nonlocal train_in_flight, peak_total

        async def one_train_group() -> None:
            nonlocal train_in_flight, peak_total
            lease = shared_pool.reserve(4)
            try:
                await lease.ready()
                train_in_flight += 4
                peak_total = max(peak_total, train_in_flight + eval_in_flight)
                await asyncio.sleep(0.015)
            finally:
                if lease.granted:
                    train_in_flight -= 4
                lease.withdraw()

        await asyncio.gather(*(one_train_group() for _ in range(8)))

    workers = [
        asyncio.create_task(
            eval_worker(
                state,
                eval_wf,
                row_q,
                out_q,
                tracker=StatsTracker(),
                rows=rows,
                shared_permits=shared_pool,
            )
        )
        for _ in range(4)
    ]

    train_task = asyncio.create_task(train_driver())
    for _ in range(num_eval):
        await out_q.get()
    await train_task
    state.shutdown_event.set()
    for w in workers:
        w.cancel()
    await asyncio.gather(*workers, return_exceptions=True)

    assert peak_total <= train_cap
    assert peak_eval <= eval_cap
    assert shared_pool.held == 0
    assert rows.permits.held == 0


@pytest.mark.asyncio
async def test_eval_clamps_oversized_group_to_shared_pool_capacity_without_deadlock():
    shared_pool = PermitPool(4)
    eval_wf = _TrackingWorkflow(group_size=8, delay=0.01)
    state = _make_state()
    rows = _make_rows(eval_cap=8, group_size=8)
    row_q: asyncio.Queue[dict] = asyncio.Queue()
    out_q: asyncio.Queue = asyncio.Queue()
    row_q.put_nowait({"task_id": "big-eval"})

    worker = asyncio.create_task(
        eval_worker(
            state,
            eval_wf,
            row_q,
            out_q,
            tracker=StatsTracker(),
            rows=rows,
            shared_permits=shared_pool,
        )
    )
    await asyncio.wait_for(out_q.get(), timeout=2.0)
    state.shutdown_event.set()
    worker.cancel()
    await asyncio.gather(worker, return_exceptions=True)

    assert shared_pool.held == 0
    assert rows.permits.held == 0


@pytest.mark.asyncio
async def test_eval_releases_both_pools_on_error_and_cancellation():
    shared_pool = PermitPool(4)
    eval_wf = _TrackingWorkflow(group_size=2, delay=0.05, fail=True)
    state = _make_state()
    rows = _make_rows(eval_cap=4, group_size=2)
    row_q: asyncio.Queue[dict] = asyncio.Queue()
    out_q: asyncio.Queue = asyncio.Queue()
    row_q.put_nowait({"task_id": "err-eval"})
    row_q.put_nowait({"task_id": "cancel-eval"})

    worker = asyncio.create_task(
        eval_worker(
            state,
            eval_wf,
            row_q,
            out_q,
            tracker=StatsTracker(),
            rows=rows,
            shared_permits=shared_pool,
        )
    )
    # First task fails inside run_group_guarded -> returns failed output, releases both pools.
    await asyncio.wait_for(out_q.get(), timeout=2.0)
    # Wait briefly until second task is mid-flight, then cancel worker.
    await asyncio.sleep(0.01)
    worker.cancel()
    await asyncio.gather(worker, return_exceptions=True)

    assert shared_pool.held == 0
    assert rows.permits.held == 0


@pytest.mark.asyncio
async def test_eval_without_shared_permits_enforces_eval_cap():
    eval_wf = _TrackingWorkflow(group_size=2, delay=0.01)
    state = _make_state()
    rows = _make_rows(eval_cap=4, group_size=2)
    row_q: asyncio.Queue[dict] = asyncio.Queue()
    out_q: asyncio.Queue = asyncio.Queue()
    for i in range(6):
        row_q.put_nowait({"task_id": f"solo-{i}"})

    workers = [
        asyncio.create_task(
            eval_worker(
                state,
                eval_wf,
                row_q,
                out_q,
                tracker=StatsTracker(),
                rows=rows,
                shared_permits=None,
            )
        )
        for _ in range(4)
    ]
    for _ in range(6):
        await out_q.get()
    state.shutdown_event.set()
    for w in workers:
        w.cancel()
    await asyncio.gather(*workers, return_exceptions=True)

    assert eval_wf.peak <= 4
    assert rows.permits.held == 0
