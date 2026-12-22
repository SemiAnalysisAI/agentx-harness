# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The golden output length is the cap on the wire, captured at send time."""

from __future__ import annotations

import orjson
import pytest

from aiperf.common.models.dataset_models import Text, Turn
from aiperf.common.models.record_models import RequestRecord
from tests.unit.workers.test_inference_client_request_id_field import (
    _client,
    _request_info,
    model_endpoint,  # noqa: F401 - pytest fixture
)


async def _send(client, info) -> RequestRecord:
    from unittest.mock import AsyncMock

    client.transport.send_request = AsyncMock(
        return_value=RequestRecord(request_info=info)
    )
    return await client.send_request(info)


@pytest.mark.asyncio
async def test_formatted_payload_cap_and_ignore_eos_are_captured(
    model_endpoint,  # noqa: F811
    monkeypatch,
):
    formatted = {
        "model": "m",
        "messages": [],
        "max_completion_tokens": 256,
        "ignore_eos": True,
    }
    client = _client(model_endpoint, monkeypatch, field=None, formatted=formatted)
    # The dataset turn says 100; the body actually sent says 256.
    turn = Turn(texts=[Text(contents=["hi"])], max_tokens=100)

    record = await _send(client, _request_info(model_endpoint, turns=[turn]))

    assert record.request_info.sent_max_tokens == 256
    assert record.request_info.sent_max_tokens_field == "max_completion_tokens"
    assert record.request_info.sent_ignore_eos is True
    assert record.request_info.max_tokens == 100


@pytest.mark.asyncio
async def test_max_completion_tokens_wins_over_legacy_max_tokens(
    model_endpoint,  # noqa: F811
    monkeypatch,
):
    formatted = {"model": "m", "max_tokens": 64, "max_completion_tokens": 128}
    client = _client(model_endpoint, monkeypatch, field=None, formatted=formatted)

    record = await _send(client, _request_info(model_endpoint, turns=[Turn()]))

    assert record.request_info.sent_max_tokens == 128
    assert record.request_info.sent_max_tokens_field == "max_completion_tokens"
    assert record.request_info.sent_ignore_eos is None


@pytest.mark.asyncio
async def test_raw_payload_cap_is_captured(
    model_endpoint,  # noqa: F811
    monkeypatch,
):
    # A credit max_tokens_override is applied to raw_payload before send.
    raw = {"model": "m", "messages": [], "max_tokens": 64, "ignore_eos": "false"}
    turn = Turn(role="user", raw_payload=raw, max_tokens=64, model="m")
    client = _client(model_endpoint, monkeypatch, field=None)

    record = await _send(client, _request_info(model_endpoint, turns=[turn]))

    assert record.request_info.sent_max_tokens == 64
    assert record.request_info.sent_max_tokens_field == "max_tokens"
    assert record.request_info.sent_ignore_eos is False


@pytest.mark.asyncio
async def test_payload_bytes_use_index_scalar(
    model_endpoint,  # noqa: F811
    monkeypatch,
):
    shared = orjson.dumps({"model": "m", "prompt": "hi", "max_tokens": 77})
    client = _client(model_endpoint, monkeypatch, field=None)
    # The mmap fast path passes the index scalar on a stub turn.
    info = _request_info(
        model_endpoint, payload_bytes=shared, turns=[Turn(max_tokens=77)]
    )

    record = await _send(client, info)

    assert record.request_info.sent_max_tokens == 77
    assert record.request_info.sent_max_tokens_field == "payload_index"
    assert record.request_info.sent_ignore_eos is None


@pytest.mark.asyncio
async def test_payload_bytes_decoded_for_request_id_are_read_directly(
    model_endpoint,  # noqa: F811
    monkeypatch,
):
    shared = orjson.dumps({"model": "m", "prompt": "hi", "max_tokens": 33})
    client = _client(model_endpoint, monkeypatch, field="rid")
    info = _request_info(
        model_endpoint, payload_bytes=shared, turns=[Turn(max_tokens=99)]
    )

    record = await _send(client, info)

    assert record.request_info.sent_max_tokens == 33
    assert record.request_info.sent_max_tokens_field == "max_tokens"


@pytest.mark.asyncio
async def test_no_cap_on_wire_is_none(
    model_endpoint,  # noqa: F811
    monkeypatch,
):
    client = _client(model_endpoint, monkeypatch, field=None, formatted={"model": "m"})

    record = await _send(client, _request_info(model_endpoint, turns=[Turn()]))

    assert record.request_info.sent_max_tokens is None
    assert record.request_info.sent_max_tokens_field is None
