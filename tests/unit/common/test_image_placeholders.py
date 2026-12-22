# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Image placeholder marking and seeded substitution."""

import base64
import copy
import io
import random
from typing import Any

import orjson
import pytest
from PIL import Image

from aiperf.common.enums import MediaType
from aiperf.common.image_placeholders import (
    IMAGE_PLACEHOLDER_TYPE,
    estimate_image_tokens,
    mark_image_placeholders,
    materialize_image_placeholders,
    parse_image_resolutions,
    png_data_url_size,
    render_placeholder_image,
)
from aiperf.common.models import Conversation, Turn
from aiperf.endpoints.payload_extraction import extract_inputs

_WORDS = [f"w{i}" for i in range(500)]


class _WordTokenizer:
    """One token per whitespace-separated word, so counts are exact."""

    def encode(self, text: str) -> list[str]:
        return text.split(" ")

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def _text(rng: random.Random, n_tokens: int) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(n_tokens))


def _conversations(n: int = 3, turns: int = 12) -> list[Conversation]:
    rng = random.Random(0)
    out = []
    for c in range(n):
        conv = Conversation(session_id=f"conv-{c}")
        conv.turns.append(
            Turn(raw_messages=[{"role": "user", "content": _text(rng, 12_000)}])
        )
        for _ in range(turns - 1):
            conv.turns.append(
                Turn(
                    raw_messages=[
                        {"role": "assistant", "content": _text(rng, 200)},
                        {"role": "user", "content": _text(rng, rng.randint(300, 3000))},
                    ]
                )
            )
        out.append(conv)
    return out


def _dump(conversations: list[Conversation]) -> bytes:
    return orjson.dumps([[t.raw_messages for t in c.turns] for c in conversations])


def _wire(conversation: Conversation) -> list[dict[str, Any]]:
    return [
        materialize_image_placeholders(m)
        for t in conversation.turns
        for m in t.raw_messages
    ]


def _count(messages: list[dict[str, Any]]) -> tuple[int, int, int]:
    """(text tokens, estimated image tokens, images) of wire messages."""
    text = image = images = 0
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            text += len(content.split(" "))
            continue
        for part in content:
            if part["type"] == "text":
                text += len(part["text"].split(" "))
            else:
                image += estimate_image_tokens(
                    *png_data_url_size(part["image_url"]["url"])
                )
                images += 1
    return text, image, images


class TestEstimator:
    @pytest.mark.parametrize(
        ("width", "height", "expected"),
        [(448, 448, 256), (896, 896, 1024), (1344, 1344, 2304), (448, 896, 512), (10, 10, 1)],
    )  # fmt: skip
    def test_estimate_image_tokens_28px_patches_expected(self, width, height, expected):
        assert estimate_image_tokens(width, height) == expected

    def test_estimate_image_tokens_custom_patch_expected(self):
        assert estimate_image_tokens(448, 448, patch_size=14) == 1024

    def test_parse_image_resolutions_list_parsed(self):
        assert parse_image_resolutions("448x448, 896X672") == [(448, 448), (896, 672)]

    @pytest.mark.parametrize(
        "value", ["", "448", "448x", "axb", "0x448", "448x448;1x1"]
    )
    def test_parse_image_resolutions_invalid_raises(self, value):
        with pytest.raises(ValueError):
            parse_image_resolutions(value)


class TestRender:
    def test_render_placeholder_image_png_of_requested_size(self):
        url = render_placeholder_image(7, 448, 896)
        assert url.startswith("data:image/png;base64,")
        image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        assert image.format == "PNG"
        assert image.size == (448, 896)
        assert png_data_url_size(url) == (448, 896)

    def test_render_placeholder_image_seed_decides_pixels(self):
        render_placeholder_image.cache_clear()
        first = render_placeholder_image(7, 448, 448)
        render_placeholder_image.cache_clear()
        assert render_placeholder_image(7, 448, 448) == first
        assert render_placeholder_image(8, 448, 448) != first

    @pytest.mark.parametrize(
        "url", [None, "https://example.com/a.png", "data:image/jpeg;base64,AAAA", "data:image/png;base64,AAAA"]
    )  # fmt: skip
    def test_png_data_url_size_not_a_png_data_url_returns_none(self, url):
        assert png_data_url_size(url) is None


class TestMark:
    def test_mark_ratio_zero_leaves_conversations_untouched(self):
        conversations = _conversations()
        before = _dump(conversations)
        messages = [t.raw_messages for c in conversations for t in c.turns]
        stats = mark_image_placeholders(
            conversations, ratio=0.0, tokenizer=_WordTokenizer()
        )
        assert stats == {"text_tokens": 0, "image_tokens": 0, "images": 0}
        assert _dump(conversations) == before
        assert all(
            t.raw_messages is m
            for t, m in zip((t for c in conversations for t in c.turns), messages, strict=True)
        )  # fmt: skip

    def test_mark_same_seed_same_placeholders(self):
        first, second = _conversations(), _conversations()
        mark_image_placeholders(first, ratio=0.05, seed=42, tokenizer=_WordTokenizer())
        mark_image_placeholders(second, ratio=0.05, seed=42, tokenizer=_WordTokenizer())
        assert _dump(first) == _dump(second)
        assert orjson.dumps([_wire(c) for c in first]) == orjson.dumps(
            [_wire(c) for c in second]
        )

    def test_mark_different_seed_different_placeholders(self):
        first, second = _conversations(), _conversations()
        mark_image_placeholders(first, ratio=0.05, seed=42, tokenizer=_WordTokenizer())
        mark_image_placeholders(second, ratio=0.05, seed=43, tokenizer=_WordTokenizer())
        assert _dump(first) != _dump(second)

    @pytest.mark.parametrize("ratio", [0.02, 0.05, 0.10, 0.25])
    def test_mark_ratio_achieved_within_tolerance(self, ratio):
        conversations = _conversations()
        original = sum(_count(_wire(c))[0] for c in conversations)
        stats = mark_image_placeholders(
            conversations, ratio=ratio, tokenizer=_WordTokenizer()
        )
        text = image = 0
        for conversation in conversations:
            t, i, _ = _count(_wire(conversation))
            text += t
            image += i
        assert stats["text_tokens"] == original
        assert stats["image_tokens"] == image
        # Every image token replaces exactly one text token.
        assert text + image == original
        assert image / original == pytest.approx(ratio, rel=0.05)

    def test_mark_every_request_prefix_near_ratio(self):
        conversation = _conversations(n=1)[0]
        mark_image_placeholders([conversation], ratio=0.05, tokenizer=_WordTokenizer())
        messages: list[dict[str, Any]] = []
        for turn in conversation.turns:
            messages.extend(
                materialize_image_placeholders(m) for m in turn.raw_messages
            )
            text, image, _ = _count(messages)
            # Within one smallest image (256 tokens) on a >= 12k token request.
            assert abs(image - 0.05 * (text + image)) <= 256

    def test_mark_only_user_messages_get_placeholders(self):
        conversations = _conversations()
        mark_image_placeholders(conversations, ratio=0.25, tokenizer=_WordTokenizer())
        for conversation in conversations:
            for turn in conversation.turns:
                for message in turn.raw_messages:
                    if message["role"] != "user":
                        assert isinstance(message["content"], str)

    def test_mark_placeholder_part_records_size_tokens_seed(self):
        conversations = _conversations(n=1)
        mark_image_placeholders(
            conversations,
            ratio=0.05,
            resolutions=[(448, 448)],
            tokenizer=_WordTokenizer(),
        )
        parts = [
            p
            for t in conversations[0].turns
            for m in t.raw_messages
            if isinstance(m["content"], list)
            for p in m["content"]
            if p["type"] == IMAGE_PLACEHOLDER_TYPE
        ]
        assert parts
        for part in parts:
            spec = part[IMAGE_PLACEHOLDER_TYPE]
            assert set(spec) == {"width", "height", "tokens", "seed"}
            assert (spec["width"], spec["height"], spec["tokens"]) == (448, 448, 256)
        assert len({p[IMAGE_PLACEHOLDER_TYPE]["seed"] for p in parts}) == len(parts)

    def test_mark_reset_context_rerender_keeps_earlier_images(self):
        rng = random.Random(1)
        first = {"role": "user", "content": _text(rng, 12_000)}
        reply = {"role": "assistant", "content": _text(rng, 200)}
        second = {"role": "user", "content": _text(rng, 6_000)}
        conversation = Conversation(session_id="conv")
        conversation.turns = [
            Turn(raw_messages=[dict(first)]),
            Turn(
                raw_messages=[dict(first), dict(reply), dict(second)],
                reset_context=True,
            ),
        ]
        mark_image_placeholders([conversation], ratio=0.05, tokenizer=_WordTokenizer())
        turn0, turn1 = (t.raw_messages for t in conversation.turns)
        assert isinstance(turn0[0]["content"], list)
        assert turn1[0] == turn0[0]
        assert isinstance(turn1[2]["content"], list)

    def test_mark_does_not_mutate_shared_message_dicts(self):
        rng = random.Random(2)
        shared = {"role": "user", "content": _text(rng, 12_000)}
        snapshot = copy.deepcopy(shared)
        conversation = Conversation(session_id="conv")
        conversation.turns = [Turn(raw_messages=[shared])]
        mark_image_placeholders([conversation], ratio=0.05, tokenizer=_WordTokenizer())
        assert shared == snapshot
        assert conversation.turns[0].raw_messages[0] is not shared

    def test_mark_without_tokenizer_uses_char_chunks(self):
        conversations = _conversations(n=1)
        before = "".join(
            m["content"] for t in conversations[0].turns for m in t.raw_messages
        )
        stats = mark_image_placeholders(conversations, ratio=0.05)
        assert stats["image_tokens"] / stats["text_tokens"] == pytest.approx(
            0.05, rel=0.05
        )
        after = "".join(
            p["text"] if isinstance(p, dict) else p
            for t in conversations[0].turns
            for m in t.raw_messages
            for p in (
                m["content"] if isinstance(m["content"], list) else [m["content"]]
            )
            if not isinstance(p, dict) or p["type"] == "text"
        )
        assert len(before) - len(after) == pytest.approx(
            4 * stats["image_tokens"], abs=8
        )


class TestMaterialize:
    def test_materialize_plain_message_returned_as_is(self):
        message = {"role": "user", "content": "hello"}
        assert materialize_image_placeholders(message) is message
        parts = {"role": "user", "content": [{"type": "text", "text": "hello"}]}
        assert materialize_image_placeholders(parts) is parts

    def test_materialize_placeholder_becomes_openai_image_url_part(self):
        spec = {"width": 448, "height": 448, "tokens": 256, "seed": 9}
        message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "before"},
                {"type": IMAGE_PLACEHOLDER_TYPE, IMAGE_PLACEHOLDER_TYPE: spec},
                {"type": "text", "text": "after"},
            ],
        }
        snapshot = copy.deepcopy(message)
        wire = materialize_image_placeholders(message)
        assert message == snapshot
        assert wire["role"] == "user"
        assert [p["type"] for p in wire["content"]] == ["text", "image_url", "text"]
        image_part = wire["content"][1]
        assert set(image_part) == {"type", "image_url"}
        assert set(image_part["image_url"]) == {"url"}
        assert image_part["image_url"]["url"] == render_placeholder_image(9, 448, 448)
        assert materialize_image_placeholders(message) == wire


class TestExtraction:
    def test_extract_inputs_counts_estimated_image_tokens(self):
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {"type": "image_url", "image_url": {"url": render_placeholder_image(1, 448, 448)}},
                        {"type": "image_url", "image_url": {"url": render_placeholder_image(2, 896, 896)}},
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    ],
                }
            ]
        }  # fmt: skip
        result = extract_inputs(
            payload, {MediaType.TEXT: {"text"}, MediaType.IMAGE: {"image_url"}}
        )
        assert result.image_count == 3
        assert result.image_tokens == 256 + 1024
        assert result.texts == ["hi"]

    def test_extract_inputs_text_only_payload_zero_image_tokens(self):
        payload = {"messages": [{"role": "user", "content": "hi"}]}
        result = extract_inputs(
            payload, {MediaType.TEXT: {"text"}, MediaType.IMAGE: {"image_url"}}
        )
        assert result.image_tokens == 0
