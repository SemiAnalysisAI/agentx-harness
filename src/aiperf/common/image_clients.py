# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Image sizes two coding agents put on the wire, and what they cost in tokens.

A screenshot handed to a coding agent is not sent as captured. The client
resizes it first, and the model then counts tokens on what it received. This
module holds both steps for the two clients ``--image-client`` selects, plus
the source-size mix the image replay draws from.

``claude_code``
    The client fits the image inside 2000x2000 and keeps the aspect ratio.
    Claude then resizes to the largest size within its edge and visual-token
    limits and counts ``ceil(w / 28) * ceil(h / 28)``. Limits here are the
    high-resolution tier (2576 px edge, 4784 tokens); the standard tier is
    1568 px and 1568 tokens.

``codex``
    The client keeps the image unless it exceeds 6000 px on an edge or
    10,000 32x32 patches (its original-detail policy). The model counts
    ``ceil(w / 32) * ceil(h / 32)`` patches, billed at 1.2 tokens each.

Sources are linked from ``tools/agentx_image_corpus/README.md``.
"""

from __future__ import annotations

import math

from aiperf.common.enums.base_enums import CaseInsensitiveStrEnum

Resolution = tuple[int, int]

CLAUDE_PATCH_PX = 28
CLAUDE_CODE_MAX_EDGE = 2000
CLAUDE_STANDARD_LIMITS = (1568, 1568)
CLAUDE_HIRES_LIMITS = (2576, 4784)

GPT_PATCH_PX = 32
GPT_PATCH_TOKEN_MULTIPLIER = 1.2
CODEX_ORIGINAL_MAX_EDGE = 6000
CODEX_ORIGINAL_MAX_PATCHES = 10_000

# Source screenshot sizes and their weights in percent. Coverage weights for
# common captures (window crops up to 16-inch laptop panels), not measured
# traffic.
IMAGE_SIZE_MIX: tuple[tuple[Resolution, float], ...] = (
    ((512, 384), 6),
    ((800, 600), 10),
    ((1024, 768), 8),
    ((1280, 720), 8),
    ((1280, 800), 10),
    ((1920, 1080), 22),
    ((2560, 1440), 12),
    ((2880, 1800), 6),
    ((3024, 1964), 10),
    ((3456, 2234), 8),
)


class ImageClient(CaseInsensitiveStrEnum):
    """Client whose image pipeline the replay imitates."""

    CLAUDE_CODE = "claude_code"
    CODEX = "codex"


DEFAULT_IMAGE_CLIENT = ImageClient.CLAUDE_CODE


def claude_code_sent_size(width: int, height: int) -> Resolution:
    """Size Claude Code uploads: fit inside 2000x2000, never enlarged."""
    scale = min(1.0, CLAUDE_CODE_MAX_EDGE / max(width, height))
    if scale == 1.0:
        return width, height
    return max(1, round(width * scale)), max(1, round(height * scale))


def _claude_fits(width: int, height: int, max_edge: int, max_tokens: int) -> bool:
    patch = CLAUDE_PATCH_PX
    cols, rows = math.ceil(width / patch), math.ceil(height / patch)
    return max(cols, rows) * patch <= max_edge and cols * rows <= max_tokens


def claude_resized_size(
    width: int,
    height: int,
    max_edge: int = CLAUDE_HIRES_LIMITS[0],
    max_tokens: int = CLAUDE_HIRES_LIMITS[1],
) -> Resolution:
    """Size Claude resizes an image to before counting tokens.

    The largest aspect-preserving size whose padded edges stay within
    ``max_edge`` and whose ``ceil(w / 28) * ceil(h / 28)`` stays within
    ``max_tokens``. Images that already fit are returned unchanged.
    """
    if _claude_fits(width, height, max_edge, max_tokens):
        return width, height
    if height > width:
        resized_h, resized_w = claude_resized_size(height, width, max_edge, max_tokens)
        return resized_w, resized_h
    aspect_ratio = width / height
    lo, hi = 1, width  # lo always fits; hi never fits
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if _claude_fits(mid, max(round(mid / aspect_ratio), 1), max_edge, max_tokens):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect_ratio), 1)


def claude_image_tokens(
    width: int,
    height: int,
    max_edge: int = CLAUDE_HIRES_LIMITS[0],
    max_tokens: int = CLAUDE_HIRES_LIMITS[1],
) -> int:
    """Visual tokens Claude counts for an image of this size."""
    resized_w, resized_h = claude_resized_size(width, height, max_edge, max_tokens)
    return math.ceil(resized_w / CLAUDE_PATCH_PX) * math.ceil(
        resized_h / CLAUDE_PATCH_PX
    )


def _gpt_patches(width: int, height: int) -> int:
    return math.ceil(width / GPT_PATCH_PX) * math.ceil(height / GPT_PATCH_PX)


def _codex_fits(width: int, height: int) -> bool:
    return (
        max(width, height) <= CODEX_ORIGINAL_MAX_EDGE
        and _gpt_patches(width, height) <= CODEX_ORIGINAL_MAX_PATCHES
    )


def codex_sent_size(width: int, height: int) -> Resolution:
    """Size Codex uploads under its original-detail policy.

    Unchanged up to 6000 px per edge and 10,000 patches. Past that the image
    is fitted to the edge limit, then shrunk by area with the patch grid
    rounded down so the result stays inside the patch budget.
    """
    if _codex_fits(width, height):
        return width, height
    edge_scale = min(1.0, CODEX_ORIGINAL_MAX_EDGE / max(width, height))
    width = max(1, round(width * edge_scale))
    height = max(1, round(height * edge_scale))
    if _codex_fits(width, height):
        return width, height
    patch = GPT_PATCH_PX
    scale = math.sqrt(patch * patch * CODEX_ORIGINAL_MAX_PATCHES / width / height)
    patches_wide = width * scale / patch
    patches_high = height * scale / patch
    scale *= min(
        math.floor(patches_wide) / patches_wide,
        math.floor(patches_high) / patches_high,
    )
    return max(1, math.floor(width * scale)), max(1, math.floor(height * scale))


def gpt_patch_tokens(width: int, height: int) -> int:
    """Tokens a 32 px patch model bills: 1.2 per patch, rounded up."""
    patches = _gpt_patches(width, height)
    # Integer form of ceil(patches * 1.2); avoids float error at exact products.
    return -(-patches * 6 // 5)


def sent_size(client: ImageClient | str, width: int, height: int) -> Resolution:
    """Size ``client`` uploads for a ``width`` x ``height`` source image."""
    if ImageClient(client) is ImageClient.CODEX:
        return codex_sent_size(width, height)
    return claude_code_sent_size(width, height)


def image_tokens(client: ImageClient | str, width: int, height: int) -> int:
    """Estimated tokens of an uploaded image as ``client``'s model counts it."""
    if ImageClient(client) is ImageClient.CODEX:
        return gpt_patch_tokens(width, height)
    return claude_image_tokens(width, height)
