# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replace a share of replayed input text with synthetic images.

Two stages keep the dataset small and the replay deterministic:

1. ``mark_image_placeholders`` runs once at dataset load. It walks each
   conversation's messages in order, accrues ``ratio * text tokens`` of image
   budget, and once the budget rounds to the smallest configured resolution
   it cuts that many text tokens out of a user message and leaves
   ``image_placeholder`` content parts in their place. A placeholder records
   the image size, its estimated token count and a per-image seed, not pixels.
2. ``materialize_image_placeholders`` runs when a request is built. It swaps
   each placeholder for an OpenAI ``image_url`` part holding a PNG data URL
   rendered from the placeholder's seed, so the same seed gives the same
   images at the same positions and a turn replayed as history keeps its
   images.

Token estimate: ``round(width / patch) * round(height / patch)`` with
``patch = 28`` by default, the Qwen2.5-VL layout (14 px ViT patches merged
2x2). It ignores per-image delimiter tokens and any server-side resize limit,
so the server's ``usage.prompt_tokens`` stays the reference for real counts.
"""

from __future__ import annotations

import base64
import hashlib
import io
import random
from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aiperf.common.models import Conversation

IMAGE_PLACEHOLDER_TYPE = "image_placeholder"
DEFAULT_IMAGE_PATCH_SIZE = 28
DEFAULT_IMAGE_RESOLUTIONS = "448x448,896x896,1344x1344"
DEFAULT_IMAGE_SEED = 42

_PNG_DATA_URL_PREFIX = "data:image/png;base64,"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Side of one flat colour cell. Coarse cells keep a 1344x1344 PNG at a few KB
# instead of the ~5 MB per-pixel noise would cost on every request.
_CELL_PX = 32
# Used when no tokenizer is available: fixed-width character chunks.
_FALLBACK_CHARS_PER_TOKEN = 4

Resolution = tuple[int, int]


def parse_image_resolutions(value: str) -> list[Resolution]:
    """Parse ``"448x448,896x896"`` into ``[(448, 448), (896, 896)]``."""
    resolutions: list[Resolution] = []
    for item in value.split(","):
        item = item.strip().lower()
        if not item:
            continue
        width, sep, height = item.partition("x")
        if not sep or not width.isdigit() or not height.isdigit():
            raise ValueError(
                f"Invalid image resolution {item!r}; expected WIDTHxHEIGHT, "
                "e.g. 448x448"
            )
        if int(width) < 1 or int(height) < 1:
            raise ValueError(f"Image resolution {item!r} must be at least 1x1")
        resolutions.append((int(width), int(height)))
    if not resolutions:
        raise ValueError("At least one image resolution is required")
    return resolutions


def estimate_image_tokens(
    width: int, height: int, patch_size: int = DEFAULT_IMAGE_PATCH_SIZE
) -> int:
    """Estimated prompt tokens of one image (see module docstring)."""
    return max(1, round(width / patch_size)) * max(1, round(height / patch_size))


def png_data_url_size(url: Any) -> Resolution | None:
    """Read ``(width, height)`` from the IHDR of a base64 PNG data URL."""
    if not isinstance(url, str) or not url.startswith(_PNG_DATA_URL_PREFIX):
        return None
    start = len(_PNG_DATA_URL_PREFIX)
    try:
        header = base64.b64decode(url[start : start + 32])
    except ValueError:
        return None
    if len(header) < 24 or header[:8] != _PNG_SIGNATURE or header[12:16] != b"IHDR":
        return None
    return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")


def _derive_seed(*parts: Any) -> int:
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big")


@lru_cache(maxsize=2048)
def render_placeholder_image(seed: int, width: int, height: int) -> str:
    """Render the PNG data URL for one placeholder. Pure function of its args."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    cells = rng.integers(
        0,
        256,
        size=(-(-height // _CELL_PX), -(-width // _CELL_PX), 3),
        dtype=np.uint8,
    )
    pixels = np.repeat(np.repeat(cells, _CELL_PX, axis=0), _CELL_PX, axis=1)
    buffer = io.BytesIO()
    Image.fromarray(pixels[:height, :width]).save(buffer, format="PNG")
    return _PNG_DATA_URL_PREFIX + base64.b64encode(buffer.getvalue()).decode("ascii")


def materialize_image_placeholders(message: dict[str, Any]) -> dict[str, Any]:
    """Return ``message`` with placeholder parts rendered as ``image_url`` parts.

    Messages without placeholders are returned as the same object.
    """
    content = message.get("content")
    if type(content) is not list:
        return message
    if not any(
        type(part) is dict and part.get("type") == IMAGE_PLACEHOLDER_TYPE
        for part in content
    ):
        return message
    parts = []
    for part in content:
        if type(part) is dict and part.get("type") == IMAGE_PLACEHOLDER_TYPE:
            spec = part[IMAGE_PLACEHOLDER_TYPE]
            url = render_placeholder_image(spec["seed"], spec["width"], spec["height"])
            part = {"type": "image_url", "image_url": {"url": url}}
        parts.append(part)
    return {**message, "content": parts}


def _pick_images(
    budget: float, max_tokens: int, sized: list[tuple[int, Resolution]]
) -> list[tuple[int, Resolution]]:
    """Greedy largest-first fill of the image-token budget.

    ``sized`` is ``(tokens, resolution)`` sorted by descending tokens. The
    budget is rounded to the nearest smallest image rather than down, so the
    achieved share does not sit below the ratio; the caller carries the
    overshoot as negative budget.
    """
    remaining = min(int(budget + sized[-1][0] / 2), max_tokens)
    picked: list[tuple[int, Resolution]] = []
    for tokens, resolution in sized:
        while tokens <= remaining:
            picked.append((tokens, resolution))
            remaining -= tokens
    return picked


def _fallback_encode(text: str) -> list[str]:
    step = _FALLBACK_CHARS_PER_TOKEN
    return [text[i : i + step] for i in range(0, len(text), step)]


def _placeholder_parts(
    tokens: list,
    picked: list[tuple[int, Resolution]],
    message_seed: int,
    decode: Callable[[list], str],
) -> list[dict[str, Any]]:
    """Cut ``picked`` worth of tokens at a seeded position; placeholders go there."""
    removed = sum(t for t, _ in picked)
    start = random.Random(message_seed).randint(0, len(tokens) - removed)
    parts: list[dict[str, Any]] = []
    if before := decode(tokens[:start]):
        parts.append({"type": "text", "text": before})
    for image_index, (image_tokens, (width, height)) in enumerate(picked):
        parts.append(
            {
                "type": IMAGE_PLACEHOLDER_TYPE,
                IMAGE_PLACEHOLDER_TYPE: {
                    "width": width,
                    "height": height,
                    "tokens": image_tokens,
                    "seed": _derive_seed(message_seed, image_index),
                },
            }
        )
    if after := decode(tokens[start + removed :]):
        parts.append({"type": "text", "text": after})
    return parts


class _PlaceholderMarker:
    """Walks one conversation at a time, carrying the image-token budget."""

    def __init__(
        self,
        ratio: float,
        seed: int,
        sized: list[tuple[int, Resolution]],
        tokenizer: Any | None,
    ) -> None:
        self.ratio = ratio
        self.seed = seed
        self.sized = sized
        self.smallest = sized[-1][0]
        self.encode: Callable[[str], list] = (
            tokenizer.encode if tokenizer is not None else _fallback_encode
        )
        self.decode: Callable[[list], str] = (
            tokenizer.decode if tokenizer is not None else "".join
        )
        self.stats = {"text_tokens": 0, "image_tokens": 0, "images": 0}
        self._budget = 0.0
        self._encoded: dict[str, list] = {}

    def mark_conversation(self, conversation: Conversation) -> None:
        self._budget = 0.0
        # A re-rendered context repeats earlier messages; tokenize each once.
        self._encoded = {}
        for turn in conversation.turns:
            messages = turn.raw_messages
            if not messages:
                continue
            if turn.reset_context:
                self._budget = 0.0
            replaced: dict[int, list[dict[str, Any]]] = {}
            for index, message in enumerate(messages):
                parts = self._mark_message(message, conversation.session_id)
                if parts is not None:
                    replaced[index] = parts
            if replaced:
                # New list and dicts: loaders may share message objects between
                # turns or forked conversations.
                turn.raw_messages = [
                    {**message, "content": replaced[i]} if i in replaced else message
                    for i, message in enumerate(messages)
                ]

    def _mark_message(
        self, message: dict[str, Any], session_id: str
    ) -> list[dict[str, Any]] | None:
        """Add the message to the budget; return its new parts if it spends any."""
        content = message.get("content")
        if not isinstance(content, str) or not content:
            return None
        tokens = self._encoded.get(content)
        if tokens is None:
            tokens = self._encoded[content] = self.encode(content)
        self.stats["text_tokens"] += len(tokens)
        self._budget += self.ratio * len(tokens)
        if message.get("role") != "user" or len(tokens) <= self.smallest:
            return None
        # Keep at least one text token so the message never becomes image-only.
        picked = _pick_images(self._budget, len(tokens) - 1, self.sized)
        if not picked:
            return None
        removed = sum(t for t, _ in picked)
        self._budget -= removed
        self.stats["image_tokens"] += removed
        self.stats["images"] += len(picked)
        message_seed = _derive_seed(self.seed, session_id, content)
        return _placeholder_parts(tokens, picked, message_seed, self.decode)


def mark_image_placeholders(
    conversations: Iterable[Conversation],
    *,
    ratio: float,
    seed: int = DEFAULT_IMAGE_SEED,
    resolutions: list[Resolution] | None = None,
    patch_size: int = DEFAULT_IMAGE_PATCH_SIZE,
    tokenizer: Any | None = None,
) -> dict[str, int]:
    """Mark image placeholders in every ``raw_messages`` conversation.

    Messages are walked in context order. Every string ``content`` adds
    ``ratio * tokens`` to a running budget; a ``role == "user"`` message
    (chat servers accept image parts there) spends it by giving up that many
    tokens at a seeded position. Unspent or overspent budget carries to the
    next message.

    A ``reset_context`` turn re-renders the whole context, so the budget
    restarts there. Position and image seeds derive from the message text, not
    the turn index, so a message that reappears unchanged in a re-rendered
    context gets the same images at the same position as before.

    ``tokenizer`` needs ``encode(str) -> list`` and ``decode(list) -> str``;
    without one, text is measured in 4-character chunks.

    Returns totals: ``text_tokens`` (before cutting), ``image_tokens``,
    ``images``.
    """
    if ratio <= 0:
        return {"text_tokens": 0, "image_tokens": 0, "images": 0}
    sized = sorted(
        (
            (estimate_image_tokens(w, h, patch_size), (w, h))
            for w, h in resolutions
            or parse_image_resolutions(DEFAULT_IMAGE_RESOLUTIONS)
        ),
        reverse=True,
    )
    marker = _PlaceholderMarker(ratio, seed, sized, tokenizer)
    for conversation in conversations:
        marker.mark_conversation(conversation)
    return marker.stats
