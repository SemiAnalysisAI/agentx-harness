<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# AgentX image corpus

Synthetic screenshots for replaying coding-agent traffic with image input.
Every image is drawn by a seeded generator: fake editor windows, terminals,
browser pages, diff views, error dialogs and chart dashboards filled with
made-up identifiers and filler text. Nothing is captured from a real screen,
repository, log or web page.

Generator: `tools/agentx_image_corpus/build.py` in
[SemiAnalysisAI/agentx-harness](https://github.com/SemiAnalysisAI/agentx-harness).
`corpus_info.json` records the seed, size mix, Pillow version and font hashes
of this build.

## Layout

- `images/*.png`: screenshots at their source resolution.
- `metadata.jsonl`: one row per image.
- `corpus_info.json`: build provenance and totals.

## Columns

| Column | Meaning |
|---|---|
| `file_name` | Path of the PNG, relative to the dataset root |
| `source_w`, `source_h` | Pixel size of the PNG |
| `kind` | `ide`, `terminal`, `browser`, `diff`, `dialog` or `chart` |
| `seed` | Seed the image was rendered from |
| `claude_code_sent_w`, `claude_code_sent_h` | Size Claude Code uploads: fit inside 2000x2000 |
| `claude_tokens_standard` | Visual tokens of the uploaded size on the standard tier (1568 px edge, 1568 tokens) |
| `claude_tokens_hires` | Visual tokens of the uploaded size on the high-resolution tier (2576 px edge, 4784 tokens) |
| `codex_original_sent_w`, `codex_original_sent_h` | Size Codex uploads with original detail: unchanged up to 6000 px and 10,000 32 px patches |
| `gpt_patch_tokens` | 32 px patches of the Codex size, times 1.2, rounded up |
| `bytes`, `sha256` | Size and digest of the PNG file |
| `license` | `CC0-1.0` |
| `synthetic` | Always `true` |

Token columns are estimates from the published formulas. The serving model's
own usage numbers are the reference.

## Source sizes

| Source pixels | Weight | Case |
|---|---:|---|
| 512x384 | 6% | Small component or short error crop |
| 800x600 | 10% | Modal or partial app window |
| 1024x768 | 8% | 4:3 window or tool screenshot |
| 1280x720 | 8% | 720p viewport |
| 1280x800 | 10% | Laptop viewport or window |
| 1920x1080 | 22% | Full HD desktop or browser |
| 2560x1440 | 12% | QHD desktop |
| 2880x1800 | 6% | 15-inch Retina-class desktop |
| 3024x1964 | 10% | 14-inch laptop panel at native pixels |
| 3456x2234 | 8% | 16-inch laptop panel at native pixels |

The weights are coverage weights, not a measured traffic distribution.

## License

CC0 1.0. The images are generated and carry no third-party content. Text is
rendered with the DejaVu fonts.
