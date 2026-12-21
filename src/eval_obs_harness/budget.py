"""Async rate limiting: dual RPM/TPM token buckets, concurrency, and daily TPD."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from types import TracebackType
from typing import Any

from .contracts import BudgetExceeded, BudgetSnapshot, RunBudgetConfig

try:  # tiktoken downloads its encoding once, then caches it locally.
    import tiktoken

    _ENCODER: Any = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - offline fallback
    _ENCODER = None


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENCODER is not None:
        try:
            return len(_ENCODER.encode(text, disallowed_special=()))
        except Exception:  # pragma: no cover
            pass
    return max(1, len(text) // 4)


class TokenBucket:
    """Classic token bucket. ``capacity`` tokens, refilled at ``rate`` tokens/second."""

    def __init__(
        self,
        capacity: float,
        rate: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.capacity = float(capacity)
        self.rate = max(float(rate), 1e-9)
        self._tokens = float(capacity)
        self._clock = clock
        self._sleep = sleep
        self._updated = clock()
        self._lock = asyncio.Lock()
        self.total_consumed = 0.0

    def _refill(self) -> None:
        now = self._clock()
        elapsed = now - self._updated
        if elapsed > 0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._updated = now

    async def acquire(self, amount: float = 1.0) -> float:
        """Block until ``amount`` tokens are available. Returns seconds waited."""
        amount = max(0.0, float(amount))
        waited = 0.0
        async with self._lock:
            while True:
                self._refill()
                if self._tokens >= amount:
                    self._tokens -= amount
                    self.total_consumed += amount
                    return waited
                deficit = amount - self._tokens
                delay = deficit / self.rate
                waited += delay
                await self._sleep(delay)

    def adjust(self, delta: float) -> None:
        """Reconcile an estimate against actual usage (may create temporary debt)."""
        self._refill()
        self._tokens = min(self.capacity, self._tokens + delta)

    @property
    def available(self) -> float:
        self._refill()
        return max(0.0, self._tokens)

    @property
    def used(self) -> float:
        return max(0.0, self.capacity - self.available)


class BudgetSlot:
    """Per-call handle returned by :meth:`RunBudget.slot`."""

    def __init__(self, budget: RunBudget, estimated_tokens: int) -> None:
        self.budget = budget
        self.estimated_tokens = estimated_tokens
        self.actual_tokens: int | None = None
        self.waited_seconds = 0.0

    def reconcile(self, actual_tokens: int) -> None:
        self.actual_tokens = max(0, int(actual_tokens))
        self.budget._reconcile(self.estimated_tokens, self.actual_tokens)


class _SlotContext:
    def __init__(self, budget: RunBudget, estimated_tokens: int) -> None:
        self._budget = budget
        self._slot = BudgetSlot(budget, estimated_tokens)

    async def __aenter__(self) -> BudgetSlot:
        await self._budget._acquire(self._slot)
        return self._slot

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._budget._release(self._slot)


class RunBudget:
    """Dual RPM+TPM buckets bounded by a semaphore, plus a persisted daily TPD cap."""

    def __init__(
        self,
        config: RunBudgetConfig,
        tpd_used: int = 0,
        tpd_window: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.config = config
        self.rpm = TokenBucket(config.max_rpm, config.max_rpm / 60.0, clock, sleep)
        self.tpm = TokenBucket(config.max_tpm, config.max_tpm / 60.0, clock, sleep)
        self.semaphore = asyncio.Semaphore(config.max_concurrency)
        self._tpd_lock = asyncio.Lock()
        self.tpd_used = tpd_used
        self.tpd_window = tpd_window or datetime.now(UTC).date().isoformat()
        self.in_flight = 0
        self._clock = clock
        self._sleep = sleep

    def slot(self, estimated_tokens: int) -> _SlotContext:
        return _SlotContext(self, max(1, estimated_tokens))

    def _roll_window(self) -> None:
        today = datetime.now(UTC).date().isoformat()
        if self.tpd_window != today:
            self.tpd_window = today
            self.tpd_used = 0

    async def _acquire(self, slot: BudgetSlot) -> None:
        self._roll_window()
        async with self._tpd_lock:
            if self.tpd_used + slot.estimated_tokens > self.config.max_tpd:
                raise BudgetExceeded(
                    "tpd",
                    f"{self.tpd_used}+{slot.estimated_tokens} > {self.config.max_tpd}",
                )
            # Reserve the estimate so concurrent workers cannot overshoot the cap.
            self.tpd_used += slot.estimated_tokens
        try:
            await self.semaphore.acquire()
            self.in_flight += 1
            rpm_wait = await self.rpm.acquire(1)
            tpm_wait = await self.tpm.acquire(slot.estimated_tokens)
            slot.waited_seconds = rpm_wait + tpm_wait
        except BaseException:
            async with self._tpd_lock:
                self.tpd_used = max(0, self.tpd_used - slot.estimated_tokens)
            raise

    def _release(self, slot: BudgetSlot) -> None:
        if slot.actual_tokens is None:
            self._reconcile(slot.estimated_tokens, slot.estimated_tokens)
        self.in_flight = max(0, self.in_flight - 1)
        self.semaphore.release()

    def _reconcile(self, estimated: int, actual: int) -> None:
        delta = actual - estimated
        self.tpd_used = max(0, self.tpd_used + delta)
        self.tpm.adjust(-delta)

    def snapshot(self) -> BudgetSnapshot:
        return BudgetSnapshot(
            rpm_used=round(self.rpm.used, 2),
            rpm_limit=self.config.max_rpm,
            tpm_used=round(self.tpm.used, 2),
            tpm_limit=self.config.max_tpm,
            tpd_used=self.tpd_used,
            tpd_limit=self.config.max_tpd,
            in_flight=self.in_flight,
            max_concurrency=self.config.max_concurrency,
        )
