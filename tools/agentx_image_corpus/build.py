#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the synthetic screenshot corpus used by ``--image-corpus``.

    python tools/agentx_image_corpus/build.py --out /tmp/agentx-image-corpus

Writes ``images/*.png``, ``metadata.jsonl`` (one row per image, the layout
Hugging Face ``imagefolder`` datasets load), ``corpus_info.json`` and a dataset
card. Every image is drawn from a seed, so the same arguments give the same
corpus. See README.md next to this file.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import orjson
import PIL
from canvas import font_files
from PIL import Image
from scenes import KIND_WEIGHTS, render

from aiperf.common.image_clients import (
    CLAUDE_STANDARD_LIMITS,
    IMAGE_SIZE_MIX,
    claude_code_sent_size,
    claude_image_tokens,
    codex_sent_size,
    gpt_patch_tokens,
)

GENERATOR_VERSION = 1
DATASET_ID = "semianalysisai/agentx-image-corpus"
CARD_FRONT_MATTER = """\
---
license: cc0-1.0
pretty_name: AgentX image corpus
tags:
  - synthetic
  - screenshots
  - benchmark
size_categories:
  - n<1K
---

"""
LICENSE = "CC0-1.0"
Resolution = tuple[int, int]
Mix = list[tuple[Resolution, float]]


def parse_mix(value: str) -> Mix:
    """Parse ``"512x384:6,800x600:10"`` into ``[((512, 384), 6.0), ...]``."""
    mix: Mix = []
    for item in value.split(","):
        size, _, weight = item.strip().lower().partition(":")
        width, _, height = size.partition("x")
        mix.append(((int(width), int(height)), float(weight or 1)))
    return mix


def apportion(weights: list[float], total: int) -> list[int]:
    """Split ``total`` by ``weights`` (largest remainder), summing exactly."""
    scale = total / sum(weights)
    exact = [w * scale for w in weights]
    counts = [int(x) for x in exact]
    by_remainder = sorted(range(len(exact)), key=lambda i: counts[i] - exact[i])
    for index in by_remainder[: total - sum(counts)]:
        counts[index] += 1
    return counts


def derive_seed(*parts: object) -> int:
    """A 48-bit seed from ``parts``; stable across runs and platforms."""
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:6], "big")


def plan(seed: int, count: int, mix: Mix) -> list[dict]:
    """One ``{index, kind, width, height, seed}`` job per image."""
    kinds = list(KIND_WEIGHTS)
    jobs: list[dict] = []
    sizes = apportion([weight for _, weight in mix], count)
    for ((width, height), _), size_count in zip(mix, sizes, strict=True):
        per_kind = apportion([KIND_WEIGHTS[k] for k in kinds], size_count)
        order = [k for k, n in zip(kinds, per_kind, strict=True) for _ in range(n)]
        random.Random(derive_seed(seed, width, height)).shuffle(order)
        for kind in order:
            index = len(jobs)
            jobs.append(
                {
                    "index": index,
                    "kind": kind,
                    "width": width,
                    "height": height,
                    "seed": derive_seed(seed, index, kind, width, height),
                }
            )
    return jobs


def metadata_row(job: dict, file_name: str, data: bytes) -> dict:
    """The metadata.jsonl row for one written image."""
    width, height = job["width"], job["height"]
    claude_w, claude_h = claude_code_sent_size(width, height)
    codex_w, codex_h = codex_sent_size(width, height)
    return {
        "file_name": file_name,
        "source_w": width,
        "source_h": height,
        "kind": job["kind"],
        "seed": job["seed"],
        "claude_code_sent_w": claude_w,
        "claude_code_sent_h": claude_h,
        "claude_tokens_standard": claude_image_tokens(
            claude_w, claude_h, *CLAUDE_STANDARD_LIMITS
        ),
        "claude_tokens_hires": claude_image_tokens(claude_w, claude_h),
        "codex_original_sent_w": codex_w,
        "codex_original_sent_h": codex_h,
        "gpt_patch_tokens": gpt_patch_tokens(codex_w, codex_h),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "license": LICENSE,
        "synthetic": True,
    }


def build_one(args: tuple[dict, str, bool]) -> dict:
    """Render, encode and write one image; returns its metadata row."""
    job, out, palette = args
    image = render(job["kind"], job["width"], job["height"], job["seed"])
    if palette:
        image = image.quantize(
            colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        )
    name = f"{job['index']:04d}_{job['kind']}_{job['width']}x{job['height']}.png"
    path = Path(out) / "images" / name
    image.save(path, format="PNG", optimize=True)
    return metadata_row(job, f"images/{name}", path.read_bytes())


def corpus_info(args: argparse.Namespace, mix: Mix, rows: list[dict]) -> dict:
    """Provenance and totals written to corpus_info.json."""
    sizes: dict[str, int] = {}
    kinds: dict[str, int] = {}
    for row in rows:
        key = f"{row['source_w']}x{row['source_h']}"
        sizes[key] = sizes.get(key, 0) + 1
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
    return {
        "dataset_id": DATASET_ID,
        "generator_version": GENERATOR_VERSION,
        "seed": args.seed,
        "count": len(rows),
        "palette": args.palette,
        "mix": [{"size": f"{w}x{h}", "weight": weight} for (w, h), weight in mix],
        "counts_by_size": sizes,
        "counts_by_kind": kinds,
        "total_bytes": sum(row["bytes"] for row in rows),
        "license": LICENSE,
        "pillow": PIL.__version__,
        "fonts": {
            role: {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for role, path in font_files().items()
        },
    }


def write_parquet(rows: list[dict], path: Path) -> None:
    """Write the metadata rows as a parquet table."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(rows), path)


def write_outputs(args: argparse.Namespace, mix: Mix, rows: list[dict]) -> dict:
    """Write metadata, corpus_info.json and the dataset card."""
    out = Path(args.out)
    if args.metadata_format == "parquet":
        write_parquet(rows, out / "metadata.parquet")
    else:
        lines = b"".join(orjson.dumps(row) + b"\n" for row in rows)
        (out / "metadata.jsonl").write_bytes(lines)
    info = corpus_info(args, mix, rows)
    (out / "corpus_info.json").write_bytes(
        orjson.dumps(info, option=orjson.OPT_INDENT_2) + b"\n"
    )
    (out / "README.md").write_text(dataset_card())
    return info


def dataset_card() -> str:
    """Hugging Face card: YAML front matter plus DATASET_CARD.md without its header."""
    body = (Path(__file__).parent / "DATASET_CARD.md").read_text()
    if body.startswith("<!--"):
        body = body.split("-->\n", 1)[1]
    return CARD_FRONT_MATTER + body.lstrip("\n")


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--count", type=int, default=400, help="number of images")
    parser.add_argument("--seed", type=int, default=42, help="corpus seed")
    parser.add_argument(
        "--mix",
        default=",".join(f"{w}x{h}:{weight:g}" for (w, h), weight in IMAGE_SIZE_MIX),
        help="WIDTHxHEIGHT:WEIGHT list of source sizes",
    )
    parser.add_argument("--jobs", type=int, default=4, help="worker processes")
    parser.add_argument(
        "--palette",
        action="store_true",
        help="quantize to a 256-colour palette (about 2.5x smaller files)",
    )
    parser.add_argument(
        "--metadata-format", choices=("jsonl", "parquet"), default="jsonl"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build the corpus and print a one-line summary."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    mix = parse_mix(args.mix)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    work = [(job, str(out), args.palette) for job in plan(args.seed, args.count, mix)]
    if args.jobs <= 1:
        rows = [build_one(item) for item in work]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(build_one, work, chunksize=4))
    info = write_outputs(args, mix, rows)
    print(
        f"{info['count']} images, {info['total_bytes'] / 1e6:.1f} MB -> {out}\n"
        f"by size: {info['counts_by_size']}\nby kind: {info['counts_by_kind']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
