# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Joins that can no longer be sent must not hold a stopped phase open."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from aiperf.common.enums import ConversationBranchMode, CreditPhase, PrerequisiteKind
from aiperf.common.models import (
    ConversationBranchInfo,
    ConversationMetadata,
    DatasetMetadata,
    TurnMetadata,
    TurnPrerequisite,
)
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.branch_orchestrator import (
    BranchOrchestrator,
    PendingBranchJoin,
    PrereqState,
)


def _orchestrator() -> BranchOrchestrator:
    """One parent whose turn 1 is gated on a SPAWN_JOIN."""
    branch = ConversationBranchInfo(
        branch_id="r:0",
        child_conversation_ids=["c"],
        mode=ConversationBranchMode.SPAWN,
    )
    conv = ConversationMetadata(
        conversation_id="r",
        turns=[
            TurnMetadata(branch_ids=["r:0"]),
            TurnMetadata(
                prerequisites=[
                    TurnPrerequisite(kind=PrerequisiteKind.SPAWN_JOIN, branch_id="r:0")
                ],
            ),
        ],
        branches=[branch],
    )
    cs = MagicMock()
    cs.dataset_metadata = DatasetMetadata(
        conversations=[conv],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    cs.get_metadata.side_effect = lambda cid: conv

    issuer = MagicMock()
    issuer.dispatch_join_turn = AsyncMock(return_value=False)

    orch = BranchOrchestrator(conversation_source=cs, credit_issuer=issuer)
    return orch


@pytest.mark.asyncio
async def test_duration_cutoff_drops_undispatchable_future_join() -> None:
    orch = _orchestrator()
    pending = PendingBranchJoin(
        parent_x_correlation_id="corr-1",
        parent_conversation_id="r",
        parent_num_turns=8,
        gated_turn_index=7,
    )
    pending.outstanding["SPAWN_JOIN:r:0"] = PrereqState()
    orch._future_joins["corr-1"] = {7: pending}
    orch._issuer.can_dispatch_join.return_value = False

    assert not pending.is_satisfied
    await orch.expire_replay_deadlines()

    assert not orch.has_pending_branch_work()
    orch._issuer.dispatch_join_turn.assert_not_awaited()


def _future_join_waiting_on_child(orch: BranchOrchestrator) -> PendingBranchJoin:
    pending = PendingBranchJoin(
        parent_x_correlation_id="corr-1",
        parent_conversation_id="r",
        parent_num_turns=8,
        gated_turn_index=7,
    )
    pending.outstanding["SPAWN_JOIN:r:0"] = PrereqState(expected=1, registered=True)
    orch._future_joins["corr-1"] = {7: pending}
    return pending


@pytest.mark.asyncio
async def test_child_finishing_after_cutoff_drops_future_join() -> None:
    orch = _orchestrator()
    pending = _future_join_waiting_on_child(orch)
    orch._issuer.can_dispatch_join.return_value = False

    await orch.expire_replay_deadlines()

    assert not pending.is_satisfied
    assert orch.has_pending_branch_work()

    await orch._satisfy_prerequisite("corr-1", 7, "SPAWN_JOIN:r:0", "child-1")

    assert pending.is_satisfied
    assert not orch.has_pending_branch_work()
    orch._issuer.dispatch_join_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_last_child_after_cutoff_drops_unsatisfied_fan_in_join() -> None:
    orch = _orchestrator()
    pending = _future_join_waiting_on_child(orch)
    pending.outstanding["SPAWN_JOIN:r:1"] = PrereqState()
    orch._issuer.can_dispatch_join.return_value = False

    await orch.expire_replay_deadlines()
    await orch._satisfy_prerequisite("corr-1", 7, "SPAWN_JOIN:r:0", "child-1")

    assert not pending.is_satisfied
    assert pending.total_outstanding == 0
    assert not orch.has_pending_branch_work()


@pytest.mark.asyncio
async def test_stopped_parent_drops_undispatchable_future_join() -> None:
    orch = _orchestrator()
    pending = PendingBranchJoin(
        parent_x_correlation_id="child-1",
        parent_conversation_id="r",
        parent_num_turns=8,
        gated_turn_index=7,
        parent_agent_depth=1,
    )
    orch._future_joins["child-1"] = {7: pending}
    orch._issuer.can_dispatch_join.return_value = True
    await orch.expire_replay_deadlines()
    assert orch.has_pending_branch_work()
    orch._issuer.can_dispatch_join.return_value = False

    await orch.on_child_stopped("child-1")

    assert not orch.has_pending_branch_work()


@pytest.mark.asyncio
async def test_stopped_parent_keeps_future_join_with_in_flight_child() -> None:
    orch = _orchestrator()
    pending = PendingBranchJoin(
        parent_x_correlation_id="child-1",
        parent_conversation_id="r",
        parent_num_turns=8,
        gated_turn_index=7,
        parent_agent_depth=1,
    )
    pending.outstanding["SPAWN_JOIN:r:0"] = PrereqState(expected=1, registered=True)
    orch._future_joins["child-1"] = {7: pending}
    orch._issuer.can_dispatch_join.return_value = False

    await orch.expire_replay_deadlines()
    await orch.on_child_stopped("child-1")

    assert orch._future_joins["child-1"][7] is pending


@pytest.mark.asyncio
async def test_cutoff_does_not_recreate_gate_from_late_parent_return() -> None:
    orch = _orchestrator()
    pending = PendingBranchJoin(
        parent_x_correlation_id="corr-1",
        parent_conversation_id="r",
        parent_num_turns=2,
        gated_turn_index=1,
    )
    pending.outstanding["SPAWN_JOIN:r:0"] = PrereqState()
    orch._future_joins["corr-1"] = {1: pending}
    credit = MagicMock(
        phase=CreditPhase.PROFILING,
        is_final_turn=False,
        turn_index=0,
        x_correlation_id="corr-1",
        conversation_id="r",
        agent_depth=0,
        parent_correlation_id=None,
        effective_root_correlation_id="corr-1",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    orch._cs.start_branch_child.return_value = MagicMock(x_correlation_id="child-1")
    orch._issuer.dispatch_first_turn = AsyncMock(return_value=True)
    orch._issuer.can_dispatch_join.return_value = False
    orch._issuer.can_dispatch_child_turn.return_value = False

    await orch.expire_replay_deadlines()
    intercepted = await orch.intercept(credit)

    assert not intercepted
    assert not orch.has_pending_branch_work()
    orch._cs.start_branch_child.assert_not_called()


@pytest.mark.parametrize(
    "complete_after_cutoff",
    [False, True],
    ids=["complete-at-cutoff", "complete-after-cutoff"],
)
@pytest.mark.asyncio
async def test_cutoff_keeps_future_join_that_can_still_dispatch(
    complete_after_cutoff: bool,
) -> None:
    orch = _orchestrator()
    pending = _future_join_waiting_on_child(orch)
    pending.outstanding["SPAWN_JOIN:r:1"] = PrereqState()
    orch._issuer.can_dispatch_join.return_value = True
    if not complete_after_cutoff:
        await orch._satisfy_prerequisite("corr-1", 7, "SPAWN_JOIN:r:0", "child-1")

    await orch.expire_replay_deadlines()
    if complete_after_cutoff:
        await orch._satisfy_prerequisite("corr-1", 7, "SPAWN_JOIN:r:0", "child-1")

    assert pending.total_outstanding == 0
    assert orch._future_joins["corr-1"][7] is pending


@pytest.mark.asyncio
async def test_join_is_kept_until_the_phase_stops_sending() -> None:
    """A warmup handoff stops issuance without expiring joins; they must survive."""
    orch = _orchestrator()
    pending = _future_join_waiting_on_child(orch)
    pending.outstanding["SPAWN_JOIN:r:1"] = PrereqState()
    orch._issuer.can_dispatch_join.return_value = False

    await orch._satisfy_prerequisite("corr-1", 7, "SPAWN_JOIN:r:0", "child-1")

    assert orch._future_joins["corr-1"][7] is pending
