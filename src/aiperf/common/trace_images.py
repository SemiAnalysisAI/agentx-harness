# SPDX-FileCopyrightText: Copyright (c) 2026 SemiAnalysis. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Send images where a trace recorded text stand-ins for them.

A trace's ``images`` rows are ``{n, end, blocks, w, h}``: image number, last hash id
of the stand-in, its length in blocks, size in pixels. Only the size matters to the
server, so the pixels are random colour cells.
"""

import asyncio
import base64
import hashlib
import io
from collections.abc import Callable
from itertools import groupby
from typing import Any

import numpy as np
from PIL import Image

_DROPPED = -1


def image_blocks(
    images: list[dict[str, int]] | None, size: int
) -> dict[int, list[int]]:
    """Tokens of every stand-in block. Negative, so they never reach the tokenizer."""
    blocks: dict[int, list[int]] = {}
    for i in images or ():
        for hash_id in range(i["end"] - i["blocks"] + 1, i["end"] + 1):
            blocks[hash_id] = [_DROPPED] * size
        blocks[i["end"]][0] = -(i["n"] << 32 | i["w"] << 16 | i["h"])
    return blocks


def decode_with_images(
    tokens: list[int], decode: Callable[[list[int]], str]
) -> str | list[dict[str, Any]]:
    """Decode to text, or to text and placeholder parts when images are inside."""
    if min(tokens, default=0) >= 0:
        return decode(tokens)
    parts: list[dict[str, Any]] = []
    for is_text, run in groupby(tokens, key=lambda t: t >= 0):
        if is_text:
            parts.append({"type": "text", "text": decode(list(run))})
        else:
            parts += [
                {"type": "image_placeholder", "image": -t} for t in run if t != _DROPPED
            ]
    return parts


def open_with_parts(conversations: list[Any], image_traces: set[str]) -> None:
    """Open every context of an image trace with parts, not a string.

    The cache-bust marker is written differently into each, so contexts that share
    their opening text would otherwise share no prefix.
    """
    for conversation in conversations:
        for k, turn in enumerate(conversation.turns):
            if turn.source_trace_id in image_traces and (k == 0 or turn.reset_context):
                first = turn.raw_messages[0]
                if isinstance(first["content"], str):
                    text = {"type": "text", "text": first["content"]}
                    turn.raw_messages[0] = {**first, "content": [text]}


def _render(part: dict[str, Any], play: str) -> dict[str, Any]:
    if part["type"] != "image_placeholder":
        return part
    image = part["image"]
    w, h = image >> 16 & 0xFFFF, image & 0xFFFF
    seed = hashlib.sha256(f"{play}:{image}".encode()).digest()
    cells = np.random.default_rng(list(seed)).integers(
        0, 256, (h // 28 + 1, w // 28 + 1, 3), np.uint8
    )
    png = io.BytesIO()
    Image.fromarray(cells).resize((w, h), Image.Resampling.NEAREST).save(png, "PNG")
    url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


async def render_images(turns: list[Any], play: str) -> None:
    """Fill in placeholders: same pixels within a play of a trace, new ones in the next."""
    for turn in turns:
        for i, message in enumerate(turn.raw_messages or ()):
            parts = message.get("content")
            if isinstance(parts, list) and any(
                p["type"] == "image_placeholder" for p in parts
            ):
                # Off the event loop: a mid-trace start sends many images at once.
                parts = await asyncio.to_thread(
                    lambda p: [_render(part, play) for part in p], parts
                )
                turn.raw_messages[i] = {**message, "content": parts}
