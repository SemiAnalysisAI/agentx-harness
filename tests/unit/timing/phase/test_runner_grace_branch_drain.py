# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A duration phase must not sit out its grace period on undispatchable joins.

Runs the real PhaseRunner, callback handler, issuer and branch orchestrator.
Turn 3 of the root joins on a child spawned by turn 0 and on one spawned by
turn 1. The phase stops sending before turn 1's child exists, so the join can
never be satisfied. Nothing is in flight, and before the fix the phase still
waited until the grace period expired.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aiperf.common.enums import ConversationBranchMode, CreditPhase, PrerequisiteKind
from aiperf.common.models import (
    ConversationBranchInfo,
    ConversationMetadata,
    DatasetMetadata,
    TurnMetadata,
    TurnPrerequisite,
)
from aiperf.credit.callback_handler import CreditCallbackHandler
from aiperf.credit.messages import CreditReturn
from aiperf.credit.structs import Credit, TurnToSend
from aiperf.plugin.enums import DatasetSamplingStrategy, TimingMode
from aiperf.timing.conversation_source import ConversationSource
from aiperf.timing.phase.runner import PhaseRunner
from tests.unit.timing.conftest import make_phase_config

DURATION_SEC = 0.3
GRACE_SEC = 3.0
EARLY_EXIT_SEC = 1.5


def _dataset() -> DatasetMetadata:
    def spawn(index: int) -> ConversationBranchInfo:
        return ConversationBranchInfo(
            branch_id=f"root:{index}",
            child_conversation_ids=[f"child-{index}"],
            mode=ConversationBranchMode.SPAWN,
        )

    root = ConversationMetadata(
        conversation_id="root",
        turns=[
            TurnMetadata(branch_ids=["root:0"]),
            TurnMetadata(branch_ids=["root:1"]),
            TurnMetadata(),
            TurnMetadata(
                prerequisites=[
                    TurnPrerequisite(
                        kind=PrerequisiteKind.SPAWN_JOIN, branch_id=f"root:{index}"
                    )
                    for index in range(2)
                ]
            ),
        ],
        branches=[spawn(0), spawn(1)],
    )
    children = [
        ConversationMetadata(
            conversation_id=f"child-{index}",
            turns=[TurnMetadata()],
            agent_depth=1,
        )
        for index in range(2)
    ]
    return DatasetMetadata(
        conversations=[root, *children],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


class _RootStrategy:
    """Send the root's turn 0, then turn 1 only when ``send_second_turn``."""

    def __init__(self, credit_issuer, send_second_turn: bool) -> None:
        self._issuer = credit_issuer
        self._send_second_turn = send_second_turn

    async def setup_phase(self) -> None: ...

    async def execute_phase(self) -> None:
        await self._issuer.issue_credit(
            TurnToSend(
                conversation_id="root",
                x_correlation_id="root-1",
                turn_index=0,
                num_turns=4,
            )
        )

    async def handle_credit_return(self, credit: Credit, *, error=None) -> None:
        is_first_root_turn = credit.turn_index == 0 and credit.agent_depth == 0
        if self._send_second_turn and is_first_root_turn:
            await self._issuer.issue_credit(TurnToSend.from_previous_credit(credit))


class _Router:
    """Return every request at once, except ``late``, returned after the cutoff."""

    def __init__(
        self, handler: CreditCallbackHandler, late: tuple[str, int] | None
    ) -> None:
        self._handler = handler
        self._late = late
        self._tasks: set[asyncio.Task] = set()
        self.sent: list[tuple[str, int]] = []
        self.cancel_all_credits = AsyncMock()
        self.wait_for_workers = AsyncMock()
        self.sticky_router = None

    async def send_credit(self, credit: Credit) -> None:
        self.sent.append((credit.conversation_id, credit.turn_index))
        late = (credit.conversation_id, credit.turn_index) == self._late
        asyncio.get_running_loop().call_later(
            DURATION_SEC + 0.2 if late else 0.01, self._return, credit
        )

    def _return(self, credit: Credit) -> None:
        task = asyncio.create_task(
            self._handler.on_credit_return(
                "worker", CreditReturn(credit=credit, first_token_sent=True)
            )
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


@pytest.mark.parametrize(
    "late",
    [None, ("child-0", 0), ("root", 1)],
    ids=["idle-at-cutoff", "child-returns-late", "parent-returns-late"],
)
async def test_grace_period_ends_when_only_undispatchable_joins_remain(
    mock_concurrency_manager,
    mock_cancellation_policy,
    late: tuple[str, int] | None,
) -> None:
    handler = CreditCallbackHandler(mock_concurrency_manager)
    router = _Router(handler, late)
    publisher = MagicMock()
    for name in (
        "publish_phase_start",
        "publish_phase_baseline_request",
        "publish_phase_sending_complete",
        "publish_phase_complete",
        "publish_progress",
    ):
        setattr(publisher, name, AsyncMock())
    runner = PhaseRunner(
        config=make_phase_config(
            phase=CreditPhase.PROFILING,
            timing_mode=TimingMode.REQUEST_RATE,
            duration_sec=DURATION_SEC,
            request_rate=10.0,
            grace_period_sec=GRACE_SEC,
        ),
        conversation_source=ConversationSource(_dataset(), MagicMock()),
        phase_publisher=publisher,
        credit_router=router,
        concurrency_manager=mock_concurrency_manager,
        cancellation_policy=mock_cancellation_policy,
        callback_handler=handler,
    )
    send_second_turn = late == ("root", 1)
    strategy = _RootStrategy(runner._credit_issuer, send_second_turn)

    with patch.object(runner, "_build_strategy", return_value=strategy):
        started = time.perf_counter()
        stats = await runner.run(is_final_phase=True)
        elapsed = time.perf_counter() - started

    expected = [("child-0", 0), ("root", 0)]
    if send_second_turn:
        expected.append(("root", 1))
    assert sorted(router.sent) == expected
    assert stats.requests_completed == stats.final_requests_sent
    assert stats.in_flight_requests == 0
    assert elapsed < EARLY_EXIT_SEC
    assert not stats.grace_period_timeout_triggered
    router.cancel_all_credits.assert_not_awaited()
