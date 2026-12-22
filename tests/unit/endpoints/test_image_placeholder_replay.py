# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Image placeholders are swapped for image_url parts when a request is built."""

import orjson
import pytest

from aiperf.common.image_placeholders import (
    IMAGE_PLACEHOLDER_TYPE,
    mark_image_placeholders,
    render_placeholder_image,
)
from aiperf.common.models import Conversation, Turn
from aiperf.endpoints.openai_chat import ChatEndpoint
from aiperf.plugin.enums import EndpointType
from tests.unit.endpoints.conftest import (
    create_endpoint_with_mock_transport,
    create_model_endpoint,
)


@pytest.fixture
def chat_endpoint():
    ep_info = create_model_endpoint(EndpointType.CHAT, streaming=True)
    return create_endpoint_with_mock_transport(ChatEndpoint, ep_info)


# One 256-token size: short test turns still take images.
_MIX = [((448, 448), 1.0)]


def _turns() -> list[Turn]:
    return [
        Turn(raw_messages=[{"role": "user", "content": "word " * 9000}]),
        Turn(
            raw_messages=[
                {"role": "assistant", "content": "ok " * 100},
                {"role": "user", "content": "more " * 4000},
            ]
        ),
    ]


def test_build_messages_placeholders_reach_wire_as_image_url(chat_endpoint):
    conversation = Conversation(session_id="conv", turns=_turns())
    stats = mark_image_placeholders([conversation], ratio=0.05, mix=_MIX)
    assert stats["images"] > 0

    messages = chat_endpoint.build_messages(conversation.turns)

    wire = orjson.dumps(messages)
    assert IMAGE_PLACEHOLDER_TYPE.encode() not in wire
    image_parts = [
        part
        for message in messages
        if isinstance(message["content"], list)
        for part in message["content"]
        if part["type"] == "image_url"
    ]
    assert len(image_parts) == stats["images"]
    for part in image_parts:
        assert part["image_url"]["url"].startswith("data:image/png;base64,")
    # Stored turns keep placeholders; pixels are never written to the dataset.
    assert b"data:image/png" not in orjson.dumps(
        [t.raw_messages for t in conversation.turns]
    )


def test_build_messages_history_prefix_identical_across_requests(chat_endpoint):
    conversation = Conversation(session_id="conv", turns=_turns())
    mark_image_placeholders([conversation], ratio=0.05, mix=_MIX)

    first = chat_endpoint.build_messages(conversation.turns[:1])
    second = chat_endpoint.build_messages(conversation.turns)

    assert orjson.dumps(second[: len(first)]) == orjson.dumps(first)


def test_build_messages_ratio_zero_byte_identical(chat_endpoint):
    baseline = orjson.dumps(chat_endpoint.build_messages(_turns()))
    conversation = Conversation(session_id="conv", turns=_turns())
    mark_image_placeholders([conversation], ratio=0.0)

    assert orjson.dumps(chat_endpoint.build_messages(conversation.turns)) == baseline


def test_build_messages_placeholder_renders_from_its_seed(chat_endpoint):
    spec = {"width": 448, "height": 448, "tokens": 256, "seed": 5}
    turn = Turn(
        raw_messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": IMAGE_PLACEHOLDER_TYPE, IMAGE_PLACEHOLDER_TYPE: spec},
                ],
            }
        ]
    )
    assert chat_endpoint.build_messages([turn]) == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "a"},
                {
                    "type": "image_url",
                    "image_url": {"url": render_placeholder_image(5, 448, 448)},
                },
            ],
        }
    ]
