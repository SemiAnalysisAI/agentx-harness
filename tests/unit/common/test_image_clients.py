# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sent sizes and token estimates of the two image clients."""

import pytest

from aiperf.common.image_clients import (
    CLAUDE_STANDARD_LIMITS,
    IMAGE_SIZE_MIX,
    ImageClient,
    claude_code_sent_size,
    claude_image_tokens,
    claude_resized_size,
    codex_sent_size,
    gpt_patch_tokens,
    image_tokens,
    sent_size,
)

# source -> Claude Code sent size, Claude tokens (standard, high-res) on the
# sent size, GPT patch tokens on the unchanged source.
_SIZES = [
    ((512, 384), (512, 384), 266, 266, 231),
    ((800, 600), (800, 600), 638, 638, 570),
    ((1024, 768), (1024, 768), 1036, 1036, 922),
    ((1280, 720), (1280, 720), 1196, 1196, 1104),
    ((1280, 800), (1280, 800), 1334, 1334, 1200),
    ((1440, 900), (1440, 900), 1550, 1716, 1566),
    ((1920, 1080), (1920, 1080), 1560, 2691, 2448),
    ((2560, 1440), (2000, 1125), 1560, 2952, 4320),
    ((2880, 1800), (2000, 1250), 1550, 3240, 6156),
    ((3024, 1964), (2000, 1299), 1568, 3384, 7068),
    ((3456, 2234), (2000, 1293), 1568, 3384, 9072),
    ((3840, 2160), (2000, 1125), 1560, 2952, 9792),
]


@pytest.mark.parametrize(("source", "sent", "standard", "hires", "gpt"), _SIZES)
def test_image_clients_reference_sizes_expected(source, sent, standard, hires, gpt):
    assert claude_code_sent_size(*source) == sent
    assert claude_image_tokens(*sent, *CLAUDE_STANDARD_LIMITS) == standard
    assert claude_image_tokens(*sent) == hires
    assert codex_sent_size(*source) == source
    assert gpt_patch_tokens(*source) == gpt

    assert sent_size("claude_code", *source) == sent
    assert image_tokens("claude_code", *sent) == hires
    assert sent_size("codex", *source) == source
    assert image_tokens("codex", *source) == gpt


def test_claude_resized_size_portrait_mirrors_landscape():
    width, height = claude_resized_size(3456, 2234, *CLAUDE_STANDARD_LIMITS)
    assert claude_resized_size(2234, 3456, *CLAUDE_STANDARD_LIMITS) == (height, width)
    assert claude_image_tokens(2234, 3456) == claude_image_tokens(3456, 2234)


def test_claude_resized_size_within_limits_unchanged():
    assert claude_resized_size(1920, 1080) == (1920, 1080)
    assert claude_resized_size(1, 1) == (1, 1)


def test_claude_resized_size_past_token_limit_shrinks_under_it():
    width, height = claude_resized_size(2576, 2576)
    assert (width, height) != (2576, 2576)
    assert claude_image_tokens(width, height) <= 4784
    # One more pixel on the long edge no longer fits.
    assert claude_image_tokens(2576, 2576) == claude_image_tokens(width, height)


@pytest.mark.parametrize("source", [(8000, 4000), (6000, 6000), (5000, 3000), (1000, 7000)])  # fmt: skip
def test_codex_sent_size_past_limits_fits_edge_and_patch_budget(source):
    width, height = codex_sent_size(*source)
    assert (width, height) != source
    assert max(width, height) <= 6000
    assert -(-width // 32) * -(-height // 32) <= 10_000
    assert width / height == pytest.approx(source[0] / source[1], rel=0.02)
    assert gpt_patch_tokens(width, height) <= 12_000


def test_codex_sent_size_edge_only_overflow_scales_to_6000():
    assert codex_sent_size(7000, 100) == (6000, 86)


def test_gpt_patch_tokens_rounds_partial_patches_up():
    assert gpt_patch_tokens(32, 32) == 2  # ceil(1.2)
    assert gpt_patch_tokens(33, 32) == 3  # 2 patches -> ceil(2.4)
    assert gpt_patch_tokens(160, 32) == 6  # 5 patches -> exactly 6


def test_image_client_lookup_case_insensitive():
    assert ImageClient("CODEX") is ImageClient.CODEX
    assert ImageClient("claude_code") is ImageClient.CLAUDE_CODE
    with pytest.raises(ValueError):
        ImageClient("qwen")


def test_image_size_mix_weights_sum_to_100():
    assert sum(weight for _, weight in IMAGE_SIZE_MIX) == 100
    assert len({size for size, _ in IMAGE_SIZE_MIX}) == len(IMAGE_SIZE_MIX)
