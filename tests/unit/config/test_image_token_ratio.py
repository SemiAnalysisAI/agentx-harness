# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--image-token-ratio`` and companions route onto the dataset."""

from typing import Any

import pytest
from pydantic import ValidationError

from aiperf.common.image_clients import ImageClient
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.flags.converter import convert_cli_to_aiperf


def _dataset(**kwargs: Any) -> Any:
    cli = CLIConfig(
        model_names=["mock-model"],
        url="http://localhost:8000",
        request_count=1,
        **kwargs,
    )
    return convert_cli_to_aiperf(cli).benchmark.get_default_dataset()


def test_image_token_ratio_unset_defaults_off():
    dataset = _dataset()
    assert dataset.image_token_ratio == 0.0
    assert dataset.image_seed == 42
    assert dataset.image_resolution == (
        "512x384:6,800x600:10,1024x768:8,1280x720:8,1280x800:10,"
        "1920x1080:22,2560x1440:12,2880x1800:6,3024x1964:10,3456x2234:8"
    )
    assert dataset.image_client is ImageClient.CLAUDE_CODE
    assert dataset.image_corpus is None


def test_image_token_ratio_flags_reach_dataset():
    dataset = _dataset(
        image_token_ratio=0.05,
        image_seed=7,
        image_resolution="448x448,672x672:3",
        image_client="codex",
        image_corpus="some-org/some-corpus",
    )
    assert dataset.image_token_ratio == 0.05
    assert dataset.image_seed == 7
    assert dataset.image_resolution == "448x448,672x672:3"
    assert dataset.image_client is ImageClient.CODEX
    assert dataset.image_corpus == "some-org/some-corpus"


def test_image_client_unknown_rejected():
    with pytest.raises(ValidationError):
        _dataset(image_token_ratio=0.05, image_client="qwen")


def test_image_resolution_bad_weight_rejected():
    with pytest.raises(ValueError, match="weight above 0"):
        _dataset(image_token_ratio=0.05, image_resolution="448x448:0")


@pytest.mark.parametrize(
    "kwargs", [{"image_token_ratio": -0.1}, {"image_token_ratio": 0.6}]
)
def test_image_token_ratio_out_of_range_rejected(kwargs):
    with pytest.raises(ValidationError):
        _dataset(**kwargs)


def test_image_resolution_malformed_rejected():
    with pytest.raises(ValueError, match="WIDTHxHEIGHT"):
        _dataset(image_token_ratio=0.05, image_resolution="448")
