# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One non-bursting credit admission budget for accelerated cache warmup."""

import asyncio
import math
from collections import deque
from time import monotonic


class CacheWarmupPacer:
    """Pace estimated input plus output tokens, not server-billed usage.

    A linear 10%-to-100% ramp starts at construction, at the KV-fill boundary.
    A single admission lock prevents multiple lanes from accumulating credits
    during an idle gap. The rolling window is an additional cap on estimated
    token reservations, not a claim about gateway accounting.
    """

    def __init__(
        self, request_rate: float | None, tpm: int | None, ramp_duration: float
    ) -> None:
        if request_rate is None and tpm is None:
            raise ValueError("At least one cache warmup rate limit is required")
        if request_rate is not None and (
            not math.isfinite(request_rate) or request_rate <= 0
        ):
            raise ValueError("Cache warmup request rate must be finite and positive")
        if tpm is not None and tpm <= 0:
            raise ValueError("Cache warmup TPM must be positive")
        if not math.isfinite(ramp_duration) or ramp_duration <= 0:
            raise ValueError("Cache warmup ramp duration must be finite and positive")
        self._request_rate = request_rate
        self._tpm = tpm
        self._ramp_duration = ramp_duration
        self._started = monotonic()
        self._last_release = self._started
        self._window: deque[tuple[float, int]] = deque()
        self._held = 0
        self._lock = asyncio.Lock()

    def _spacing(self, tokens: int) -> float:
        """Integrate the rising rate from the last actual release."""
        work = max(
            1 / self._request_rate if self._request_rate else 0.0,
            60 * tokens / self._tpm if self._tpm else 0.0,
        )
        elapsed = self._last_release - self._started
        remaining = max(0.0, self._ramp_duration - elapsed)
        if not remaining:
            return work
        slope = 0.9 / self._ramp_duration
        fraction = 1.0 - slope * remaining
        available = (fraction + 1.0) * remaining / 2
        if work >= available:
            return remaining + work - available
        # Stable positive root of fraction * dt + slope * dt² / 2 = work.
        return 2 * work / (fraction + math.sqrt(fraction * fraction + 2 * slope * work))

    def _budget_delay(self, tokens: int, now: float) -> float:
        if self._tpm is None:
            return 0.0
        while self._window and now >= self._window[0][0] + 60:
            self._held -= self._window.popleft()[1]
        needed = self._held + tokens - self._tpm
        if needed <= 0:
            return 0.0
        for timestamp, amount in self._window:
            needed -= amount
            if needed <= 0:
                return max(0.0, timestamp + 60 - now)
        raise RuntimeError("Cache warmup TPM ledger is inconsistent")

    async def wait_turn(self, tokens: int) -> None:
        """Pace one send; the existing issuer owns cancellation and handoff."""
        if tokens <= 0:
            raise ValueError("Cache warmup estimated tokens must be positive")
        if self._tpm is not None and tokens > self._tpm:
            raise ValueError(
                f"Cache warmup request estimate {tokens} exceeds TPM budget {self._tpm}"
            )
        async with self._lock:
            while True:
                now = monotonic()
                delay = max(
                    self._last_release + self._spacing(tokens) - now,
                    self._budget_delay(tokens, now),
                )
                if delay <= 0:
                    self._last_release = now
                    if self._tpm is not None:
                        self._window.append((now, tokens))
                        self._held += tokens
                    return
                await asyncio.sleep(delay)
