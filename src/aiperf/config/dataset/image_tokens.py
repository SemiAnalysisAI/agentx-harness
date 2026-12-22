# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image-token replacement options shared by every dataset variant.

Applied by the dataset composer to conversations that carry pre-rendered
``raw_messages`` (trace replay); see ``aiperf.common.image_placeholders``.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field, field_validator

from aiperf.common.image_placeholders import (
    DEFAULT_IMAGE_RESOLUTIONS,
    DEFAULT_IMAGE_SEED,
    parse_image_resolutions,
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
            "to replace with synthetic images, e.g. 0.05 for 5%. The text is cut "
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
            description="Seed for image placement and image pixels. The same "
            "seed gives the same images at the same positions.",
        ),
    ]

    image_resolution: Annotated[
        str,
        Field(
            default=DEFAULT_IMAGE_RESOLUTIONS,
            description="Comma-separated WIDTHxHEIGHT sizes the inserted images "
            "are drawn from, largest first until the token budget is spent. "
            "Estimated tokens per image are (width/28)*(height/28).",
        ),
    ]

    @field_validator("image_resolution")
    @classmethod
    def _validate_image_resolution(cls, value: str) -> str:
        parse_image_resolutions(value)
        return value
