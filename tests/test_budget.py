from __future__ import annotations

import asyncio
import time

import pytest

from eval_obs_harness.budget import RunBudget, TokenBucket, estimate_tokens
from eval_obs_harness.contracts import BudgetExceeded, RunBudgetConfig


def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") >= 1


async def test_token_bucket_waits_when_depleted() -> None:
    bucket = TokenBucket(capacity=2, rate=20.0)  # refill one token every 50ms
    assert await bucket.acquire(1) == 0.0
    assert await bucket.acquire(1) == 0.0
    started = time.monotonic()
    waited = await bucket.acquire(1)
    elapsed = time.monotonic() - started
    assert waited > 0.0
    assert elapsed >= 0.03


async def test_tpd_cap_and_reconciliation() -> None:
    budget = RunBudget(RunBudgetConfig(max_tpd=100))
    async with budget.slot(60) as slot:
        slot.reconcile(40)
    assert budget.tpd_used == 40
    async with budget.slot(60):
        pass
    assert budget.tpd_used == 100
    with pytest.raises(BudgetExceeded) as excinfo:
        async with budget.slot(1):
            pass
    assert excinfo.value.kind == "tpd"


async def test_unreconciled_slot_charges_estimate() -> None:
    budget = RunBudget(RunBudgetConfig(max_tpd=1000))
    async with budget.slot(75):
        pass
    assert budget.tpd_used == 75


async def test_concurrency_is_bounded() -> None:
    budget = RunBudget(RunBudgetConfig(max_concurrency=2, max_rpm=600, max_tpm=60000))
    active = 0
    peak = 0

    async def work() -> None:
        nonlocal active, peak
        async with budget.slot(10):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.03)
            active -= 1

    await asyncio.gather(*(work() for _ in range(6)))
    assert peak == 2
    assert budget.in_flight == 0
    assert budget.semaphore._value == 2


async def test_rpm_rate_limit_enforced() -> None:
    now = [0.0]

    async def fake_sleep(delay: float) -> None:
        now[0] += delay

    budget = RunBudget(
        RunBudgetConfig(max_rpm=2, max_tpm=60_000, max_concurrency=4),
        clock=lambda: now[0],
        sleep=fake_sleep,
    )
    async with budget.slot(10) as first, budget.slot(10) as second, budget.slot(10) as third:
        first.reconcile(10)
        second.reconcile(10)
        third.reconcile(10)
        # capacity 2 at 2/60 per second -> third acquire waits ~30s
        assert third.waited_seconds > 29.0
    assert now[0] > 29.0


async def test_tpd_skips_when_exceeded_reports_kind() -> None:
    budget = RunBudget(RunBudgetConfig(max_tpd=10))
    with pytest.raises(BudgetExceeded, match="tpd"):
        async with budget.slot(50):
            pass


def test_snapshot() -> None:
    budget = RunBudget(RunBudgetConfig(max_rpm=10, max_tpm=1000, max_tpd=5000))
    snap = budget.snapshot()
    assert snap.rpm_limit == 10
    assert snap.tpd_limit == 5000
    assert snap.in_flight == 0
