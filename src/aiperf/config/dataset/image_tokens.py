# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image-token replacement options shared by every dataset variant.

Applied by the dataset composer to conversations that carry pre-rendered
``raw_messages`` (trace replay); see ``aiperf.common.image_placeholders``.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field, field_validator

from aiperf.common.image_clients import DEFAULT_IMAGE_CLIENT, ImageClient
from aiperf.common.image_placeholders import (
    DEFAULT_IMAGE_RESOLUTIONS,
    DEFAULT_IMAGE_SEED,
    parse_image_mix,
)
from aiperf.config.base import BaseConfig


class ImageTokenRatioMixin(BaseConfig):
    """Adds ``image_token_ratio`` and its companions to a dataset variant."""

    image_token_ratio: Annotated[
        float,
        Field(
            default=0.0,
            ge=0.0,
            le=0.5,
            description="Share of each replayed conversation's input text tokens "
            "to replace with images, e.g. 0.05 for 5%. The text is cut "
            "from user messages and the same estimated number of image tokens is "
            "inserted as OpenAI image_url content parts, so input length stays "
            "about the same. 0 disables it. Only applies to datasets that replay "
            "pre-rendered messages (trace replay).",
        ),
    ]

    image_seed: Annotated[
        int,
        Field(
            default=DEFAULT_IMAGE_SEED,
            description="Seed for image placement, image choice and synthetic "
            "image pixels. The same seed gives the same images at the same "
            "positions.",
        ),
    ]

    image_resolution: Annotated[
        str,
        Field(
            default=DEFAULT_IMAGE_RESOLUTIONS,
            description="Comma-separated WIDTHxHEIGHT[:WEIGHT] source screenshot "
            "sizes the inserted images are drawn from. The weight is the relative "
            "draw frequency and defaults to 1. The default is a mix of screenshot "
            "sizes from small window crops to 16-inch laptop panels. With "
            "image_corpus, only corpus images of these sizes are used.",
        ),
    ]

    image_client: Annotated[
        ImageClient,
        Field(
            default=DEFAULT_IMAGE_CLIENT,
            description="Coding agent whose image handling the replay imitates. "
            "It decides the size each source image is sent at and the token "
            "estimate. claude_code fits the image inside 2000x2000 and counts "
            "ceil(w/28)*ceil(h/28) tokens after Claude's own resize limits "
            "(2576 px edge, 4784 tokens). codex sends the image unchanged up to "
            "6000 px and 10,000 32 px patches and counts 1.2 tokens per patch.",
        ),
    ]

    image_corpus: Annotated[
        str | None,
        Field(
            default=None,
            description="Image corpus to take the inserted images from: a local "
            "folder or a Hugging Face dataset id. The folder holds PNG files and "
            "a metadata.jsonl or metadata.parquet with file_name, source_w and "
            "source_h per image. Unset renders synthetic colour-cell images.",
        ),
    ]

    @field_validator("image_resolution")
    @classmethod
    def _validate_image_resolution(cls, value: str) -> str:
        parse_image_mix(value)
        return value
