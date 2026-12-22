# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the synthetic screenshot corpus generator."""

import filecmp
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import orjson
import pytest
from PIL import Image

from aiperf.common.image_clients import (
    CLAUDE_STANDARD_LIMITS,
    IMAGE_SIZE_MIX,
    claude_code_sent_size,
    claude_image_tokens,
    gpt_patch_tokens,
)
from aiperf.common.image_placeholders import load_image_corpus, resolve_image_corpus

_TOOL_DIR = Path(__file__).resolve().parents[3] / "tools" / "agentx_image_corpus"
_SMALL_MIX = "320x240:1,2560x1440:1"


@pytest.fixture(scope="module")
def build() -> ModuleType:
    """The generator script, loaded the way running it loads it."""
    # build.py imports its sibling modules by bare name.
    sys.path.insert(0, str(_TOOL_DIR))
    try:
        spec = importlib.util.spec_from_file_location(
            "agentx_image_corpus_build", _TOOL_DIR / "build.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(_TOOL_DIR))


def _build(build: ModuleType, out: Path, *extra: str) -> list[dict]:
    args = ["--out", str(out), "--count", "6", "--mix", _SMALL_MIX, "--jobs", "1"]
    assert build.main([*args, *extra]) == 0
    return [
        orjson.loads(line)
        for line in (out / "metadata.jsonl").read_bytes().splitlines()
    ]


def test_apportion_default_mix_400_images_expected_counts(build):
    counts = build.apportion([weight for _, weight in IMAGE_SIZE_MIX], 400)
    assert counts == [24, 40, 32, 32, 40, 88, 48, 24, 40, 32]


@pytest.mark.parametrize("total", [0, 1, 7, 99, 401])
def test_apportion_sums_to_total(build, total):
    counts = build.apportion([6, 10, 8, 8, 10, 22, 12, 6, 10, 8], total)
    assert sum(counts) == total
    assert all(count >= 0 for count in counts)


def test_parse_mix_weight_optional(build):
    assert build.parse_mix("1366x768:4, 800X600") == [
        ((1366, 768), 4.0),
        ((800, 600), 1.0),
    ]


def test_plan_same_seed_same_jobs_and_unique_image_seeds(build):
    mix = build.parse_mix(_SMALL_MIX)
    jobs = build.plan(42, 40, mix)
    assert jobs == build.plan(42, 40, mix)
    assert jobs != build.plan(43, 40, mix)
    assert [job["index"] for job in jobs] == list(range(40))
    assert len({job["seed"] for job in jobs}) == 40
    assert {job["kind"] for job in jobs} == set(build.KIND_WEIGHTS)
    assert sum(job["width"] == 320 for job in jobs) == 20


@pytest.mark.parametrize(
    "kind", ["ide", "terminal", "browser", "diff", "dialog", "chart"]
)
def test_render_each_kind_rgb_image_of_requested_size(build, kind):
    image = build.render(kind, 512, 384, 7)
    assert image.mode == "RGB"
    assert image.size == (512, 384)
    # A drawn screenshot, not a flat fill.
    assert len(image.getcolors(maxcolors=1 << 20)) > 8


def test_main_writes_images_and_metadata_matching_the_files(build, tmp_path):
    out = tmp_path / "corpus"
    rows = _build(build, out)
    assert len(rows) == 6
    assert sorted(p.name for p in out.iterdir()) == [
        "README.md",
        "corpus_info.json",
        "images",
        "metadata.jsonl",
    ]
    for row in rows:
        size = (row["source_w"], row["source_h"])
        with Image.open(out / row["file_name"]) as image:
            assert image.format == "PNG"
            assert image.size == size
        sent = claude_code_sent_size(*size)
        assert (row["claude_code_sent_w"], row["claude_code_sent_h"]) == sent
        assert row["claude_tokens_hires"] == claude_image_tokens(*sent)
        assert row["claude_tokens_standard"] == claude_image_tokens(
            *sent, *CLAUDE_STANDARD_LIMITS
        )
        assert (row["codex_original_sent_w"], row["codex_original_sent_h"]) == size
        assert row["gpt_patch_tokens"] == gpt_patch_tokens(*size)
        assert row["bytes"] == (out / row["file_name"]).stat().st_size
        assert row["license"] == "CC0-1.0"
        assert row["synthetic"] is True
    info = orjson.loads((out / "corpus_info.json").read_bytes())
    assert info["count"] == 6
    assert info["counts_by_size"] == {"320x240": 3, "2560x1440": 3}
    assert info["total_bytes"] == sum(row["bytes"] for row in rows)

    resolve_image_corpus.cache_clear()
    assert load_image_corpus(str(out)) == sorted(
        (row["file_name"], (row["source_w"], row["source_h"])) for row in rows
    )
    resolve_image_corpus.cache_clear()


def test_main_same_seed_byte_identical_corpus(build, tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    assert _build(build, first) == _build(build, second)
    names = sorted(p.name for p in (first / "images").iterdir())
    match, mismatch, errors = filecmp.cmpfiles(
        first / "images", second / "images", names, shallow=False
    )
    assert (len(match), mismatch, errors) == (6, [], [])
    assert _build(build, tmp_path / "c", "--seed", "7") != _build(build, first)


def test_main_palette_writes_smaller_palette_pngs(build, tmp_path):
    rgb = _build(build, tmp_path / "rgb")
    palette = _build(build, tmp_path / "palette", "--palette")
    with Image.open(tmp_path / "palette" / palette[0]["file_name"]) as image:
        assert image.mode == "P"
    assert sum(r["bytes"] for r in palette) < sum(r["bytes"] for r in rgb)
