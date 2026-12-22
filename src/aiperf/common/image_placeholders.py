# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replace a share of replayed input text with images.

Two stages keep the dataset small and the replay deterministic:

1. ``mark_image_placeholders`` runs once at dataset load. It walks each
   conversation's messages in order and accrues ``ratio * text tokens`` of
   image budget. It draws the next image from a weighted mix of screenshot
   sizes and, once the budget covers it, cuts that many text tokens out of a
   user message and leaves an ``image_placeholder`` content part in their
   place. A placeholder records the size sent on the wire, its estimated
   token count and either a pixel seed or a corpus file, not pixels.
2. ``materialize_image_placeholders`` runs when a request is built. It swaps
   each placeholder for an OpenAI ``image_url`` part holding a PNG data URL,
   so the same seed gives the same images at the same positions and a turn
   replayed as history keeps its images.

Images come from one of two sources. Without a corpus the pixels are flat
colour cells rendered from the placeholder's seed. With a corpus
(``--image-corpus``, a local folder or a Hugging Face dataset id) they are
that corpus's PNG files, resized the way the selected client would resize
them before upload.

Sent size and token estimate follow ``aiperf.common.image_clients``. The
estimate ignores per-image delimiter tokens and the serving model's own
tokenizer, so the server's ``usage.prompt_tokens`` stays the reference for
real counts.
"""

from __future__ import annotations

import base64
import hashlib
import io
import random
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING, Any

import orjson

from aiperf.common.image_clients import (
    DEFAULT_IMAGE_CLIENT,
    IMAGE_SIZE_MIX,
    ImageClient,
    Resolution,
    image_tokens,
    sent_size,
)

if TYPE_CHECKING:
    from aiperf.common.models import Conversation

IMAGE_PLACEHOLDER_TYPE = "image_placeholder"
DEFAULT_IMAGE_RESOLUTIONS = ",".join(
    f"{width}x{height}:{weight:g}" for (width, height), weight in IMAGE_SIZE_MIX
)
DEFAULT_IMAGE_SEED = 42

_PNG_DATA_URL_PREFIX = "data:image/png;base64,"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_HEADER_BYTES = 24
# Side of one flat colour cell. Coarse cells keep a 3456x2234 PNG at a few KB
# instead of the megabytes per-pixel noise would cost on every request.
_CELL_PX = 32
# Used when no tokenizer is available: fixed-width character chunks.
_FALLBACK_CHARS_PER_TOKEN = 4
# User messages whose length decides which image sizes are worth queueing.
_ROOM_WINDOW = 16
_CORPUS_METADATA_JSONL = "metadata.jsonl"
_CORPUS_METADATA_PARQUET = "metadata.parquet"

WeightedResolution = tuple[Resolution, float]


@dataclass(frozen=True, slots=True)
class ImageChoice:
    """One image the marker can place: what it costs and what goes on the wire."""

    tokens: int
    width: int
    height: int
    source: Resolution
    file: str | None = None


def _parse_mix_item(item: str) -> WeightedResolution:
    size, sep, weight_text = item.partition(":")
    width, x, height = size.partition("x")
    if not x or not width.isdigit() or not height.isdigit():
        raise ValueError(
            f"Invalid image resolution {item!r}; expected WIDTHxHEIGHT or "
            "WIDTHxHEIGHT:WEIGHT, e.g. 1920x1080 or 1920x1080:22"
        )
    if int(width) < 1 or int(height) < 1:
        raise ValueError(f"Image resolution {item!r} must be at least 1x1")
    weight = 1.0
    if sep:
        try:
            weight = float(weight_text)
        except ValueError:
            weight = -1.0
        if not 0 < weight < float("inf"):
            raise ValueError(f"Image resolution {item!r} needs a weight above 0")
    return (int(width), int(height)), weight


def parse_image_mix(value: str) -> list[WeightedResolution]:
    """Parse ``"800x600:10,1920x1080:22"`` into sizes with draw weights.

    The weight is optional and defaults to 1, so ``"800x600,1920x1080"`` draws
    both sizes equally often.
    """
    mix = [
        _parse_mix_item(item.strip().lower())
        for item in value.split(",")
        if item.strip()
    ]
    if not mix:
        raise ValueError("At least one image resolution is required")
    return mix


def parse_image_resolutions(value: str) -> list[Resolution]:
    """Parse ``"800x600,1920x1080:22"`` into ``[(800, 600), (1920, 1080)]``."""
    return [resolution for resolution, _ in parse_image_mix(value)]


def _png_size(header: bytes) -> Resolution | None:
    if (
        len(header) < _PNG_HEADER_BYTES
        or header[:8] != _PNG_SIGNATURE
        or header[12:16] != b"IHDR"
    ):
        return None
    return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")


def png_data_url_size(url: Any) -> Resolution | None:
    """Read ``(width, height)`` from the IHDR of a base64 PNG data URL."""
    if not isinstance(url, str) or not url.startswith(_PNG_DATA_URL_PREFIX):
        return None
    start = len(_PNG_DATA_URL_PREFIX)
    try:
        header = base64.b64decode(url[start : start + 32])
    except ValueError:
        return None
    return _png_size(header)


def _derive_seed(*parts: Any) -> int:
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _png_data_url(png: bytes) -> str:
    return _PNG_DATA_URL_PREFIX + base64.b64encode(png).decode("ascii")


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
    return _png_data_url(buffer.getvalue())


@lru_cache(maxsize=8)
def resolve_image_corpus(corpus: str) -> Path:
    """Folder of an image corpus: a local directory or a Hugging Face dataset.

    An existing directory wins. Anything else is taken as a dataset repo id
    and fetched (or found in the local Hugging Face cache) once per process.
    """
    path = Path(corpus).expanduser()
    if path.is_dir():
        return path.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=corpus, repo_type="dataset"))


def _corpus_rows(root: Path) -> list[dict[str, Any]]:
    """Metadata rows of a corpus; falls back to the PNG files themselves."""
    jsonl = root / _CORPUS_METADATA_JSONL
    if jsonl.is_file():
        return [orjson.loads(line) for line in jsonl.read_bytes().splitlines() if line]
    parquet = root / _CORPUS_METADATA_PARQUET
    if parquet.is_file():
        import pyarrow.parquet as pq

        return pq.read_table(parquet).to_pylist()
    rows = []
    for path in sorted(root.rglob("*.png")):
        with path.open("rb") as file:
            size = _png_size(file.read(_PNG_HEADER_BYTES))
        if size is not None:
            rows.append(
                {
                    "file_name": path.relative_to(root).as_posix(),
                    "source_w": size[0],
                    "source_h": size[1],
                }
            )
    return rows


def load_image_corpus(corpus: str) -> list[tuple[str, Resolution]]:
    """``(file_name, (source_w, source_h))`` of every image in a corpus.

    Reads ``metadata.jsonl`` or ``metadata.parquet`` (columns ``file_name``,
    ``source_w``, ``source_h``) in the corpus folder. A folder without
    metadata is scanned for PNG files and their sizes are read from the files.
    """
    root = resolve_image_corpus(corpus)
    images = [
        (str(row["file_name"]), (int(row["source_w"]), int(row["source_h"])))
        for row in _corpus_rows(root)
    ]
    if not images:
        raise ValueError(f"Image corpus {corpus!r} has no images ({root})")
    return sorted(images)


@lru_cache(maxsize=512)
def load_corpus_image(corpus: str, file: str, width: int, height: int) -> str:
    """PNG data URL of one corpus image at the size a client sends.

    A PNG that is already ``width`` x ``height`` goes out as stored. Anything
    else is resized with Lanczos resampling and re-encoded as PNG.
    """
    data = (resolve_image_corpus(corpus) / file).read_bytes()
    if _png_size(data[:_PNG_HEADER_BYTES]) != (width, height):
        from PIL import Image

        with Image.open(io.BytesIO(data)) as image:
            resized = image.convert("RGB").resize(
                (width, height), Image.Resampling.LANCZOS
            )
        buffer = io.BytesIO()
        resized.save(buffer, format="PNG")
        data = buffer.getvalue()
    return _png_data_url(data)


def _materialize_part(spec: dict[str, Any]) -> dict[str, Any]:
    if spec.get("file"):
        url = load_corpus_image(
            spec["corpus"], spec["file"], spec["width"], spec["height"]
        )
    else:
        url = render_placeholder_image(spec["seed"], spec["width"], spec["height"])
    return {"type": "image_url", "image_url": {"url": url}}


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
            part = _materialize_part(part[IMAGE_PLACEHOLDER_TYPE])
        parts.append(part)
    return {**message, "content": parts}


def _choice(
    client: ImageClient | str, source: Resolution, file: str | None = None
) -> ImageChoice:
    width, height = sent_size(client, *source)
    return ImageChoice(image_tokens(client, width, height), width, height, source, file)


def build_image_choices(
    mix: list[WeightedResolution],
    client: ImageClient | str = DEFAULT_IMAGE_CLIENT,
    corpus: str | None = None,
) -> tuple[list[ImageChoice], list[float]]:
    """Images the marker draws from, with their draw weights.

    Without a corpus there is one choice per size in ``mix``. With a corpus
    every image whose source size is in ``mix`` is a choice, and a size's
    weight is split evenly over its images, so sizes still follow the mix.
    A corpus that shares no size with ``mix`` is drawn from uniformly.
    """
    if corpus is None:
        return [_choice(client, size) for size, _ in mix], [w for _, w in mix]
    images = load_image_corpus(corpus)
    size_weight: dict[Resolution, float] = {}
    for size, weight in mix:
        size_weight[size] = size_weight.get(size, 0.0) + weight
    per_size: dict[Resolution, int] = {}
    for _, size in images:
        per_size[size] = per_size.get(size, 0) + 1
    if not size_weight.keys() & per_size.keys():
        return [_choice(client, size, file) for file, size in images], [1.0] * len(
            images
        )
    kept = [(file, size) for file, size in images if size in size_weight]
    return (
        [_choice(client, size, file) for file, size in kept],
        [size_weight[size] / per_size[size] for _, size in kept],
    )


def _fallback_encode(text: str) -> list[str]:
    step = _FALLBACK_CHARS_PER_TOKEN
    return [text[i : i + step] for i in range(0, len(text), step)]


def _placeholder_spec(
    choice: ImageChoice, seed: int, corpus: str | None
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "width": choice.width,
        "height": choice.height,
        "tokens": choice.tokens,
        "seed": seed,
    }
    if choice.file is not None:
        spec["corpus"] = corpus
        spec["file"] = choice.file
    return spec


def _placeholder_parts(
    tokens: list,
    picked: list[ImageChoice],
    *,
    message_seed: int,
    decode: Callable[[list], str],
    corpus: str | None,
) -> list[dict[str, Any]]:
    """Cut ``picked`` worth of tokens at a seeded position; placeholders go there."""
    removed = sum(choice.tokens for choice in picked)
    start = random.Random(message_seed).randint(0, len(tokens) - removed)
    parts: list[dict[str, Any]] = []
    if before := decode(tokens[:start]):
        parts.append({"type": "text", "text": before})
    for image_index, choice in enumerate(picked):
        spec = _placeholder_spec(
            choice, _derive_seed(message_seed, image_index), corpus
        )
        parts.append({"type": IMAGE_PLACEHOLDER_TYPE, IMAGE_PLACEHOLDER_TYPE: spec})
    if after := decode(tokens[start + removed :]):
        parts.append({"type": "text", "text": after})
    return parts


class _PlaceholderMarker:
    """Walks one conversation at a time, carrying the image-token budget."""

    def __init__(
        self,
        *,
        ratio: float,
        seed: int,
        choices: list[ImageChoice],
        weights: list[float],
        tokenizer: Any | None,
        corpus: str | None = None,
    ) -> None:
        self.ratio = ratio
        self.seed = seed
        self.choices = choices
        self.weights = weights
        self.cum_weights = list(accumulate(weights))
        self.smallest = min(choice.tokens for choice in choices)
        self.largest = max(choice.tokens for choice in choices)
        self.corpus = corpus
        self.encode: Callable[[str], list] = (
            tokenizer.encode if tokenizer is not None else _fallback_encode
        )
        self.decode: Callable[[list], str] = (
            tokenizer.decode if tokenizer is not None else "".join
        )
        self.stats: dict[str, Any] = {
            "text_tokens": 0,
            "image_tokens": 0,
            "images": 0,
            "sizes": {},
        }
        self._budget = 0.0
        self._next: ImageChoice | None = None
        self._rooms: deque[int] = deque(maxlen=_ROOM_WINDOW)
        self._encoded: dict[str, list] = {}

    def _restart(self) -> None:
        self._budget = 0.0
        self._next = None
        self._rooms.clear()

    def mark_conversation(self, conversation: Conversation) -> None:
        self._restart()
        # A re-rendered context repeats earlier messages; tokenize each once.
        self._encoded = {}
        for turn in conversation.turns:
            messages = turn.raw_messages
            if not messages:
                continue
            if turn.reset_context:
                self._restart()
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
        message_seed = _derive_seed(self.seed, session_id, content)
        # Keep at least one text token so the message never becomes image-only.
        picked = self._pick_images(
            len(tokens) - 1, random.Random(_derive_seed(message_seed, "pick"))
        )
        if not picked:
            return None
        self.stats["image_tokens"] += sum(choice.tokens for choice in picked)
        self.stats["images"] += len(picked)
        sizes = self.stats["sizes"]
        for choice in picked:
            sizes[choice.source] = sizes.get(choice.source, 0) + 1
        return _placeholder_parts(
            tokens,
            picked,
            message_seed=message_seed,
            decode=self.decode,
            corpus=self.corpus,
        )

    def _pick_images(self, room: int, rng: random.Random) -> list[ImageChoice]:
        """Spend the budget on images that fit in ``room`` text tokens.

        The next image is drawn from the mix before the budget can pay for it
        and waits until it can, so the sizes placed follow the mix instead of
        favouring whatever is cheapest. An image is placed once the budget
        reaches half its cost: rounding to the nearest image rather than down
        keeps the achieved share from sitting below the ratio, and the
        overshoot carries as negative budget.

        When the budget covers the waiting image but this message is too short
        for it, a smaller one from the mix goes in and the waiting image stays
        queued for a longer message. Draws are limited to images that fit one
        of the last few user messages, so a conversation of short messages
        does not queue an image it can never place.
        """
        self._rooms.append(room)
        reach = max(self._rooms)
        picked: list[ImageChoice] = []
        while True:
            if self._next is None or self._next.tokens > reach:
                self._next = self._draw(reach, rng)
            choice = self._next
            if choice is None or choice.tokens > 2 * self._budget:
                return picked
            if choice.tokens > room:
                choice = self._draw(room, rng)
                if choice is None:
                    return picked
            else:
                self._next = None
            picked.append(choice)
            room -= choice.tokens
            self._budget -= choice.tokens

    def _draw(self, limit: int, rng: random.Random) -> ImageChoice | None:
        """Weighted draw among the images that cost at most ``limit`` tokens."""
        if limit >= self.largest:
            return rng.choices(self.choices, cum_weights=self.cum_weights)[0]
        fitting = [i for i, c in enumerate(self.choices) if c.tokens <= limit]
        if not fitting:
            return None
        weights = [self.weights[i] for i in fitting]
        return self.choices[rng.choices(fitting, weights=weights)[0]]


def mark_image_placeholders(
    conversations: Iterable[Conversation],
    *,
    ratio: float,
    seed: int = DEFAULT_IMAGE_SEED,
    mix: list[WeightedResolution] | None = None,
    client: ImageClient | str = DEFAULT_IMAGE_CLIENT,
    corpus: str | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Mark image placeholders in every ``raw_messages`` conversation.

    Messages are walked in context order. Every string ``content`` adds
    ``ratio * tokens`` to a running budget; a ``role == "user"`` message
    (chat servers accept image parts there) spends it by giving up that many
    tokens at a seeded position. Unspent or overspent budget carries to the
    next message.

    ``mix`` is the weighted list of source sizes to draw from (default
    ``IMAGE_SIZE_MIX``). ``client`` decides the size each source is sent at
    and what it costs. ``corpus`` is a local folder or a Hugging Face dataset
    id to take the images from; without it they are rendered from a seed.

    A ``reset_context`` turn re-renders the whole context, so the budget
    restarts there. Position, image draws and image seeds derive from the
    message text, not the turn index, so a message that reappears unchanged in
    a re-rendered context gets the same images at the same position as before.

    ``tokenizer`` needs ``encode(str) -> list`` and ``decode(list) -> str``;
    without one, text is measured in 4-character chunks.

    Returns totals: ``text_tokens`` (before cutting), ``image_tokens``,
    ``images``, and ``sizes`` (images placed per source ``(width, height)``).
    """
    if ratio <= 0:
        return {"text_tokens": 0, "image_tokens": 0, "images": 0, "sizes": {}}
    if corpus is not None:
        root = Path(corpus).expanduser()
        if root.is_dir():
            # Workers resolve the corpus again; an absolute path survives a
            # different working directory.
            corpus = str(root.resolve())
    choices, weights = build_image_choices(mix or list(IMAGE_SIZE_MIX), client, corpus)
    marker = _PlaceholderMarker(
        ratio=ratio,
        seed=seed,
        choices=choices,
        weights=weights,
        tokenizer=tokenizer,
        corpus=corpus,
    )
    for conversation in conversations:
        marker.mark_conversation(conversation)
    return marker.stats
