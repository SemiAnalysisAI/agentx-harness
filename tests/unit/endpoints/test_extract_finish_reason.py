# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""finish_reason is exported per record by the output-length check."""

import pytest
from pytest import param

from aiperf.common.models import RequestRecord
from aiperf.endpoints.base_endpoint import BaseEndpoint
from aiperf.endpoints.openai_chat import ChatEndpoint
from aiperf.endpoints.openai_completions import CompletionsEndpoint
from aiperf.endpoints.openai_embeddings import EmbeddingsEndpoint
from aiperf.plugin.enums import EndpointType
from tests.unit.endpoints.test_is_truncated import (
    _body,
    _chat_chunk,
    _completion_chunk,
    _endpoint,
    _stream,
)

_USAGE_ONLY = {"object": "chat.completion.chunk", "choices": [], "usage": {"completion_tokens": 8}}  # fmt: skip


@pytest.mark.parametrize(
    "record, expected",
    [
        param(_stream(_chat_chunk(None, {"content": "a"}), _chat_chunk("length"), _USAGE_ONLY, "[DONE]"), "length", id="stream-length-before-usage"),
        param(_stream(_chat_chunk(None, {"content": "a"}), _chat_chunk("stop")), "stop", id="stream-stop"),
        param(_stream(_chat_chunk(None, {"content": "a"})), None, id="stream-no-finish"),
        param(_body({"choices": [{"index": 0, "message": {"content": "x"}, "finish_reason": "tool_calls"}]}), "tool_calls", id="body-tool-calls"),
        param(RequestRecord(responses=[]), None, id="empty"),
    ],
)  # fmt: skip
def test_chat_finish_reason(record, expected) -> None:
    endpoint = _endpoint(ChatEndpoint, EndpointType.CHAT)
    assert endpoint.extract_finish_reason(record) == expected


def test_completions_finish_reason() -> None:
    endpoint = _endpoint(CompletionsEndpoint, EndpointType.COMPLETIONS)
    record = _stream(_completion_chunk(None), _completion_chunk("length"))
    assert endpoint.extract_finish_reason(record) == "length"


def test_endpoints_without_stop_reason_return_none() -> None:
    endpoint = _endpoint(EmbeddingsEndpoint, EndpointType.EMBEDDINGS)
    record = _stream(_chat_chunk("length"))
    assert endpoint.extract_finish_reason(record) is None
    # The parser frees responses after extraction; a freed list reads as None.
    freed = RequestRecord(responses=[])
    freed.responses = None
    assert BaseEndpoint._choices_finish_reason(freed) is None
