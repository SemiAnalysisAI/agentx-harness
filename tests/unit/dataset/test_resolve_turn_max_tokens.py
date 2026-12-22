# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The payload index stores the cap that goes on the wire."""

import pytest

from aiperf.common.models.dataset_models import Turn
from aiperf.dataset.memory_map_utils import _resolve_turn_max_tokens


@pytest.mark.parametrize(
    "turn_max, raw, expected",
    [
        (100, {"max_completion_tokens": 256}, 256),
        (100, {"max_tokens": 64}, 64),
        (100, {"messages": []}, 100),
        (None, {"max_tokens": 64}, 64),
        (100, None, 100),
        (None, {"max_tokens": True}, None),
    ],
)  # fmt: skip
def test_wire_cap_wins_over_turn_scalar(turn_max, raw, expected) -> None:
    turn = Turn(max_tokens=turn_max, raw_payload=raw)
    assert _resolve_turn_max_tokens(turn) == expected
