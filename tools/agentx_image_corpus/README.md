<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AgentX image corpus generator

Builds the synthetic screenshot corpus that `--image-corpus` replays. Every
image is drawn with Pillow from a seed: editor windows, terminals, browser
pages, diff views, error dialogs and chart dashboards, filled with made-up
identifiers and filler text. Nothing is captured from a real screen,
repository, log or web page.

## Build

Run from the repository root with the project environment active (the
generator imports `aiperf.common.image_clients` for the size and token
columns, and uses the DejaVu fonts that ship with matplotlib):

```bash
python tools/agentx_image_corpus/build.py --out /tmp/agentx-image-corpus
```

| Option | Default | Meaning |
|---|---|---|
| `--out` | required | Output folder |
| `--count` | `400` | Number of images |
| `--seed` | `42` | Corpus seed |
| `--mix` | the table below | `WIDTHxHEIGHT:WEIGHT` list of source sizes, e.g. add `1366x768:4` |
| `--jobs` | `4` | Worker processes |
| `--palette` | off | Quantize to 256 colours, about 2.5x smaller files |
| `--metadata-format` | `jsonl` | `jsonl` or `parquet` |

The default build is 400 RGB PNGs, about 73 MB.

The same arguments give the same files, byte for byte, with the same Pillow
build and fonts. `corpus_info.json` records the Pillow version and font
hashes so a rebuild can be checked against them. `--jobs` does not change the
output.

## Output

```
images/NNNN_<kind>_<W>x<H>.png   screenshots at source resolution
metadata.jsonl                   one row per image
corpus_info.json                 seed, mix, counts, Pillow and font versions
README.md                        dataset card (copied from DATASET_CARD.md)
```

The folder loads as a Hugging Face `imagefolder` dataset and is laid out for
upload as a dataset repo (planned id: `semianalysisai/agentx-image-corpus`).
The generator does not upload anything.

`metadata.jsonl` columns: `file_name`, `source_w`, `source_h`, `kind`, `seed`,
`claude_code_sent_w`, `claude_code_sent_h`, `claude_tokens_standard`,
`claude_tokens_hires`, `codex_original_sent_w`, `codex_original_sent_h`,
`gpt_patch_tokens`, `bytes`, `sha256`, `license` (`CC0-1.0`), `synthetic`.
[DATASET_CARD.md](DATASET_CARD.md) describes each one.

## Use in a replay

```bash
aiperf profile ... --image-token-ratio 0.05 \
  --image-corpus /tmp/agentx-image-corpus --image-client claude_code
```

`--image-corpus` takes a local folder or a Hugging Face dataset id. The
replay reads `file_name`, `source_w` and `source_h`, picks images by the
`--image-resolution` weights, and resizes each one to the size
`--image-client` would upload.

## Sizes each client sends

Source sizes and weights are coverage weights for common captures, not a
measured traffic distribution.

| Source | Weight | Claude Code sends | Claude tokens, standard / high-res | Codex sends | GPT patch tokens |
|---|---:|---|---:|---|---:|
| 512x384 | 6% | 512x384 | 266 / 266 | 512x384 | 231 |
| 800x600 | 10% | 800x600 | 638 / 638 | 800x600 | 570 |
| 1024x768 | 8% | 1024x768 | 1,036 / 1,036 | 1024x768 | 922 |
| 1280x720 | 8% | 1280x720 | 1,196 / 1,196 | 1280x720 | 1,104 |
| 1280x800 | 10% | 1280x800 | 1,334 / 1,334 | 1280x800 | 1,200 |
| 1920x1080 | 22% | 1920x1080 | 1,560 / 2,691 | 1920x1080 | 2,448 |
| 2560x1440 | 12% | 2000x1125 | 1,560 / 2,952 | 2560x1440 | 4,320 |
| 2880x1800 | 6% | 2000x1250 | 1,550 / 3,240 | 2880x1800 | 6,156 |
| 3024x1964 | 10% | 2000x1299 | 1,568 / 3,384 | 3024x1964 | 7,068 |
| 3456x2234 | 8% | 2000x1293 | 1,568 / 3,384 | 3456x2234 | 9,072 |

Where the numbers come from:

- Claude Code fits an image inside 2000x2000 before upload and keeps the
  aspect ratio. The resize code is readable in the published package
  ([2.1.80 `cli.js`](https://cdn.jsdelivr.net/npm/@anthropic-ai/claude-code@2.1.80/cli.js#L1047));
  the sizes above were checked against
  [2.1.354](https://registry.npmjs.org/@anthropic-ai/claude-code/2.1.354).
- Claude counts `ceil(w / 28) * ceil(h / 28)` visual tokens after resizing to
  fit an edge and token limit: 1568 px and 1568 tokens on the standard tier,
  2576 px and 4784 tokens on the high-resolution tier
  ([vision limits](https://platform.claude.com/docs/en/build-with-claude/vision),
  [resize reference](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates#how-claude-resizes-and-pads-images)).
  `--image-client claude_code` uses the high-resolution tier.
- Codex keeps an image unchanged up to 6000 px per edge and 10,000 32 px
  patches under its original-detail policy
  ([limits](https://github.com/openai/codex/blob/def35dcf1e9d26e96d542cbe87d9db15d088cb6b/codex-rs/utils/image/src/lib.rs#L80-L97),
  [resize math](https://github.com/openai/codex/blob/def35dcf1e9d26e96d542cbe87d9db15d088cb6b/codex-rs/utils/image/src/lib.rs#L387-L449),
  [policy selection](https://github.com/openai/codex/blob/def35dcf1e9d26e96d542cbe87d9db15d088cb6b/codex-rs/core/src/image_preparation.rs#L516-L562)).
- GPT patch models count `ceil(w / 32) * ceil(h / 32)` patches at 1.2 tokens
  each ([images and vision guide](https://developers.openai.com/api/docs/guides/images-vision)).
- 2880x1800, 3024x1964 and 3456x2234 are the native panel sizes of 15-, 14-
  and 16-inch MacBook Pro displays
  ([15-inch](https://support.apple.com/en-la/111971),
  [14- and 16-inch](https://www.apple.com/hk/en/macbook-pro/specs/)).

The token columns are estimates from these formulas. The serving model's own
usage numbers are the reference.

## Files

| File | Role |
|---|---|
| `build.py` | CLI: plans the images, renders them in worker processes, writes metadata |
| `scenes.py` | The six screenshot kinds and `render(kind, width, height, seed)` |
| `canvas.py` | Drawing surface, themes, fonts |
| `pages.py`, `charts.py` | Browser page bodies and chart panels |
| `textgen.py` | Seeded identifiers, code-like lines, logs and prose |
| `DATASET_CARD.md` | Card copied into the corpus as `README.md` |
