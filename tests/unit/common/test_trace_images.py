# SPDX-FileCopyrightText: Copyright (c) 2026 SemiAnalysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import base64
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from aiperf.common.trace_images import (
    decode_with_images,
    image_blocks,
    open_with_parts,
    render_images,
)

ROW = {"n": 3, "end": 12, "blocks": 2, "w": 560, "h": 420}


def _decode(tokens: list[int]) -> str:
    return " ".join(map(str, tokens))


def _render(play: str) -> list[dict]:
    parts = decode_with_images([5, *image_blocks([ROW], 4)[12], 6], _decode)
    turn = SimpleNamespace(raw_messages=[{"role": "user", "content": parts}])
    asyncio.run(render_images([turn], play))
    return turn.raw_messages[0]["content"]


def test_stand_in_becomes_one_placeholder_between_the_text() -> None:
    blocks = image_blocks([ROW], 4)
    assert sorted(blocks) == [11, 12] and all(len(b) == 4 for b in blocks.values())
    parts = decode_with_images([5, *blocks[11], *blocks[12], 6], _decode)
    assert [p["type"] for p in parts] == ["text", "image_placeholder", "text"]
    assert [p.get("text") for p in parts] == ["5", None, "6"]


@pytest.mark.parametrize("tokens", [[], [0, 1, 2]])
def test_text_without_images_stays_a_string(tokens: list[int]) -> None:
    assert image_blocks(None, 4) == {}
    assert decode_with_images(tokens, _decode) == _decode(tokens)


def test_rendered_image_has_the_recorded_size_and_is_stable_within_a_play() -> None:
    first = _render("play-1")
    url = first[1]["image_url"]["url"]
    png = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert png.size == (560, 420)
    assert _render("play-1") == first
    assert _render("play-2") != first


def test_only_image_traces_open_with_parts() -> None:
    def conversation(trace: str) -> SimpleNamespace:
        turn = SimpleNamespace(
            source_trace_id=trace,
            reset_context=False,
            raw_messages=[{"role": "user", "content": "hi"}],
        )
        return SimpleNamespace(turns=[turn])

    a, b = conversation("images"), conversation("text")
    open_with_parts([a, b], {"images"})
    assert a.turns[0].raw_messages[0]["content"] == [{"type": "text", "text": "hi"}]
    assert b.turns[0].raw_messages[0]["content"] == "hi"
