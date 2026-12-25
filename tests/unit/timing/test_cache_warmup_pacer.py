# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from aiperf.timing.cache_warmup_pacer import CacheWarmupPacer


@pytest.mark.parametrize(
    "rate,tpm,tokens,expected",
    [
        (5, None, 800_000, 0.2),
        (None, 60_000_000, 800_000, 0.8),
        (5, 60_000_000, 100_000, 0.2),
        (5, 60_000_000, 800_000, 0.8),
    ],
)
def test_spacing_uses_stricter_limit(
    rate: float | None, tpm: int | None, tokens: int, expected: float
) -> None:
    pacer = CacheWarmupPacer(rate, tpm, 60)
    pacer._last_release = pacer._started + 60
    assert pacer._spacing(tokens) == pytest.approx(expected)


def test_ramp_integrates_rate_without_jump() -> None:
    pacer = CacheWarmupPacer(5, None, 60)
    first = pacer._spacing(1)
    assert 0.1 * first + 0.9 / 60 * first**2 / 2 == pytest.approx(0.2)
    pacer._last_release = pacer._started + 30
    middle = pacer._spacing(1)
    pacer._last_release = pacer._started + 60
    assert first > middle > pacer._spacing(1)


@pytest.mark.asyncio
async def test_idle_does_not_accumulate_burst() -> None:
    with patch("aiperf.timing.cache_warmup_pacer.monotonic", return_value=0) as clock:
        pacer = CacheWarmupPacer(5, None, 60)
        clock.return_value = 120
        await pacer.wait_turn(1)
        assert pacer._last_release == 120
        assert pacer._spacing(1) == pytest.approx(0.2)


@pytest.mark.asyncio
async def test_token_window_expires_old_reservations() -> None:
    with patch("aiperf.timing.cache_warmup_pacer.monotonic", return_value=0) as clock:
        pacer = CacheWarmupPacer(None, 100, 1)
        clock.return_value = 61
        await pacer.wait_turn(100)
        assert pacer._budget_delay(1, 120) == pytest.approx(1)
        assert pacer._budget_delay(1, 121) == 0


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_consume_budget() -> None:
    pacer = CacheWarmupPacer(0.01, 500, 60)
    waiting = asyncio.Event()

    async def block(delay: float) -> None:
        waiting.set()
        await asyncio.Event().wait()

    with patch("aiperf.timing.cache_warmup_pacer.asyncio.sleep", block):
        task = asyncio.create_task(pacer.wait_turn(100))
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not pacer._lock.locked()
    assert pacer._held == 0


@pytest.mark.asyncio
async def test_ramp_concurrent_admission_obeys_rolling_budget() -> None:
    now = 0.0
    releases: list[tuple[float, int]] = []

    async def advance(delay: float) -> None:
        nonlocal now
        now += delay

    async def send(cost: int) -> None:
        await pacer.wait_turn(cost)
        releases.append((now, cost))

    with (
        patch("aiperf.timing.cache_warmup_pacer.monotonic", side_effect=lambda: now),
        patch(
            "aiperf.timing.cache_warmup_pacer.asyncio.sleep",
            new=AsyncMock(side_effect=advance),
        ),
    ):
        pacer = CacheWarmupPacer(5, 100, 30)
        await asyncio.gather(*(send(cost) for cost in (1, 3, 1, 6) * 30))

    assert len(releases) == 120
    for index, (timestamp, _) in enumerate(releases):
        assert (
            sum(cost for ts, cost in releases[: index + 1] if ts + 60 > timestamp)
            <= 100
        )
        if index:
            assert timestamp - releases[index - 1][0] >= 0.2 - 1e-9


@pytest.mark.asyncio
async def test_oversized_request_rejected() -> None:
    pacer = CacheWarmupPacer(None, 100, 60)
    with pytest.raises(ValueError, match="exceeds TPM budget"):
        await pacer.wait_turn(101)
