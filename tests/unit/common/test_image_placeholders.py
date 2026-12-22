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
from aiperf.common.image_clients import IMAGE_SIZE_MIX, image_tokens
from aiperf.common.image_placeholders import (
    DEFAULT_IMAGE_RESOLUTIONS,
    IMAGE_PLACEHOLDER_TYPE,
    build_image_choices,
    load_corpus_image,
    load_image_corpus,
    mark_image_placeholders,
    materialize_image_placeholders,
    parse_image_mix,
    parse_image_resolutions,
    png_data_url_size,
    render_placeholder_image,
    resolve_image_corpus,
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


# 256 and 1024 tokens for claude_code: small enough for every test message.
_SMALL_MIX = [((448, 448), 1.0), ((896, 896), 1.0)]


def _conversations(
    n: int = 3, turns: int = 12, lo: int = 300, hi: int = 3000
) -> list[Conversation]:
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
                        {"role": "user", "content": _text(rng, rng.randint(lo, hi))},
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


def _long_conversation(session_id: str, turns: int, tokens: int) -> Conversation:
    """Cheap long user messages; a per-message tag keeps their seeds apart."""
    conversation = Conversation(session_id=session_id)
    for index in range(turns):
        conversation.turns.append(
            Turn(raw_messages=[{"role": "user", "content": f"m{index} " + "w " * tokens + "end"}])
        )  # fmt: skip
    return conversation


def _placeholders(conversations: list[Conversation]) -> list[dict[str, Any]]:
    return [
        part[IMAGE_PLACEHOLDER_TYPE]
        for conversation in conversations
        for turn in conversation.turns
        for message in turn.raw_messages
        if isinstance(message["content"], list)
        for part in message["content"]
        if part["type"] == IMAGE_PLACEHOLDER_TYPE
    ]


def _count(
    messages: list[dict[str, Any]], client: str = "claude_code"
) -> tuple[int, int, int]:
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
                image += image_tokens(
                    client, *png_data_url_size(part["image_url"]["url"])
                )
                images += 1
    return text, image, images


class TestParse:
    def test_parse_image_resolutions_list_parsed(self):
        assert parse_image_resolutions("448x448, 896X672") == [(448, 448), (896, 672)]

    def test_parse_image_mix_weight_optional_defaults_to_one(self):
        assert parse_image_mix("800x600:10, 1920x1080, 512x384:0.5") == [
            ((800, 600), 10.0),
            ((1920, 1080), 1.0),
            ((512, 384), 0.5),
        ]

    def test_default_image_resolutions_is_the_screenshot_mix(self):
        assert parse_image_mix(DEFAULT_IMAGE_RESOLUTIONS) == [
            (size, float(weight)) for size, weight in IMAGE_SIZE_MIX
        ]

    @pytest.mark.parametrize(
        "value",
        ["", "448", "448x", "axb", "0x448", "448x448;1x1", "448x448:0", "448x448:-1", "448x448:abc", "448x448:", "448x448:inf", "448x448:nan"],
    )  # fmt: skip
    def test_parse_image_mix_invalid_raises(self, value):
        with pytest.raises(ValueError):
            parse_image_mix(value)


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
        assert stats == {"text_tokens": 0, "image_tokens": 0, "images": 0, "sizes": {}}
        assert _dump(conversations) == before
        assert all(
            t.raw_messages is m
            for t, m in zip((t for c in conversations for t in c.turns), messages, strict=True)
        )  # fmt: skip

    def test_mark_same_seed_same_placeholders(self):
        first, second = _conversations(), _conversations()
        mark_image_placeholders(first, ratio=0.05, seed=42, tokenizer=_WordTokenizer())
        mark_image_placeholders(second, ratio=0.05, seed=42, tokenizer=_WordTokenizer())
        assert _placeholders(first)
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
        conversations = _conversations(lo=1100)
        original = sum(_count(_wire(c))[0] for c in conversations)
        stats = mark_image_placeholders(
            conversations, ratio=ratio, mix=_SMALL_MIX, tokenizer=_WordTokenizer()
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
        # Each conversation ends within half its largest image of the target.
        assert abs(image - ratio * original) <= len(conversations) * 512

    @pytest.mark.parametrize(
        ("client", "largest"), [("claude_code", 3384), ("codex", 9072)]
    )
    def test_mark_default_mix_each_conversation_within_half_largest_image(
        self, client, largest
    ):
        conversations = [_long_conversation(f"conv-{i}", 30, 12_000) for i in range(2)]
        mark_image_placeholders(
            conversations, ratio=0.05, client=client, tokenizer=_WordTokenizer()
        )
        for conversation in conversations:
            text, image, images = _count(_wire(conversation), client)
            assert images > 0
            assert abs(image - 0.05 * (text + image)) <= largest / 2 + 1

    def test_mark_every_request_prefix_near_ratio(self):
        conversation = _conversations(n=1, lo=1100)[0]
        mark_image_placeholders(
            [conversation], ratio=0.05, mix=_SMALL_MIX, tokenizer=_WordTokenizer()
        )
        messages: list[dict[str, Any]] = []
        for turn in conversation.turns:
            messages.extend(
                materialize_image_placeholders(m) for m in turn.raw_messages
            )
            text, image, _ = _count(messages)
            # Within half the largest image (1024 tokens) on a >= 12k token request.
            assert abs(image - 0.05 * (text + image)) <= 513

    def test_mark_default_mix_sizes_follow_weights(self):
        conversation = _long_conversation("conv", 400, 12_000)
        stats = mark_image_placeholders(
            [conversation], ratio=0.25, tokenizer=_WordTokenizer()
        )
        assert stats["image_tokens"] / stats["text_tokens"] == pytest.approx(
            0.25, rel=0.01
        )
        total = stats["images"]
        assert total > 400
        for size, weight in IMAGE_SIZE_MIX:
            # Loose bound: 500-odd draws leave a few points of sampling noise.
            assert stats["sizes"][size] / total == pytest.approx(weight / 100, abs=0.05)

    def test_mark_short_messages_take_smaller_images_and_reach_ratio(self):
        conversation = _long_conversation("conv", 300, 1_500)
        stats = mark_image_placeholders(
            [conversation], ratio=0.05, tokenizer=_WordTokenizer()
        )
        assert stats["image_tokens"] / stats["text_tokens"] == pytest.approx(
            0.05, rel=0.05
        )
        # 1280x800 costs 1,334 tokens and fits; 1920x1080 costs 2,691 and never does.
        assert max(spec["tokens"] for spec in _placeholders([conversation])) <= 1500
        assert (1920, 1080) not in stats["sizes"]

    def test_mark_only_user_messages_get_placeholders(self):
        conversations = _conversations()
        mark_image_placeholders(conversations, ratio=0.25, tokenizer=_WordTokenizer())
        assert _placeholders(conversations)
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
            mix=[((448, 448), 1.0)],
            tokenizer=_WordTokenizer(),
        )
        specs = _placeholders(conversations)
        assert specs
        for spec in specs:
            assert set(spec) == {"width", "height", "tokens", "seed"}
            assert (spec["width"], spec["height"], spec["tokens"]) == (448, 448, 256)
        assert len({spec["seed"] for spec in specs}) == len(specs)

    @pytest.mark.parametrize(
        ("client", "expected"),
        [("claude_code", (2000, 1125, 2952)), ("codex", (2560, 1440, 4320))],
    )
    def test_mark_client_decides_sent_size_and_tokens(self, client, expected):
        conversation = _long_conversation("conv", 12, 12_000)
        stats = mark_image_placeholders(
            [conversation],
            ratio=0.05,
            mix=[((2560, 1440), 1.0)],
            client=client,
            tokenizer=_WordTokenizer(),
        )
        specs = _placeholders([conversation])
        assert specs
        assert {(s["width"], s["height"], s["tokens"]) for s in specs} == {expected}
        assert stats["sizes"] == {(2560, 1440): len(specs)}
        wire = _wire(conversation)
        sizes = {
            png_data_url_size(part["image_url"]["url"])
            for message in wire
            if isinstance(message["content"], list)
            for part in message["content"]
            if part["type"] == "image_url"
        }
        assert sizes == {expected[:2]}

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
        mark_image_placeholders(
            [conversation],
            ratio=0.05,
            mix=[((448, 448), 1.0)],
            tokenizer=_WordTokenizer(),
        )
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
        mark_image_placeholders(
            [conversation], ratio=0.05, mix=_SMALL_MIX, tokenizer=_WordTokenizer()
        )
        assert shared == snapshot
        assert conversation.turns[0].raw_messages[0] is not shared

    def test_mark_without_tokenizer_uses_char_chunks(self):
        conversations = _conversations(n=1)
        before = "".join(
            m["content"] for t in conversations[0].turns for m in t.raw_messages
        )
        stats = mark_image_placeholders(
            conversations, ratio=0.05, mix=[((448, 448), 1.0)]
        )
        # Within half of one 256-token image.
        assert abs(stats["image_tokens"] - 0.05 * stats["text_tokens"]) <= 128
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


_CORPUS_SIZES = [(800, 600), (800, 600), (2560, 1440), (640, 480)]


def _png(size: tuple[int, int], shade: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (shade, 40, 90)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def corpus(tmp_path):
    """Four PNGs with a metadata.jsonl; 640x480 is not in the default mix."""
    resolve_image_corpus.cache_clear()
    load_corpus_image.cache_clear()
    root = tmp_path / "corpus"
    (root / "images").mkdir(parents=True)
    rows = []
    for index, size in enumerate(_CORPUS_SIZES):
        name = f"images/{index:04d}.png"
        (root / name).write_bytes(_png(size, 20 * index))
        rows.append({"file_name": name, "source_w": size[0], "source_h": size[1]})
    (root / "metadata.jsonl").write_bytes(b"\n".join(orjson.dumps(r) for r in rows))
    yield root
    resolve_image_corpus.cache_clear()
    load_corpus_image.cache_clear()


class TestCorpus:
    def test_load_image_corpus_reads_metadata_jsonl(self, corpus):
        assert load_image_corpus(str(corpus)) == [
            (f"images/{index:04d}.png", size)
            for index, size in enumerate(_CORPUS_SIZES)
        ]

    def test_load_image_corpus_reads_metadata_parquet(self, corpus):
        pa = pytest.importorskip("pyarrow")
        pq = pytest.importorskip("pyarrow.parquet")
        rows = [orjson.loads(line) for line in (corpus / "metadata.jsonl").read_bytes().splitlines()]  # fmt: skip
        (corpus / "metadata.jsonl").unlink()
        pq.write_table(pa.Table.from_pylist(rows), corpus / "metadata.parquet")
        assert len(load_image_corpus(str(corpus))) == len(_CORPUS_SIZES)

    def test_load_image_corpus_without_metadata_reads_png_headers(self, corpus):
        (corpus / "metadata.jsonl").unlink()
        (corpus / "images" / "notes.txt").write_text("not an image")
        assert load_image_corpus(str(corpus)) == [
            (f"images/{index:04d}.png", size)
            for index, size in enumerate(_CORPUS_SIZES)
        ]

    def test_load_image_corpus_empty_folder_raises(self, tmp_path):
        resolve_image_corpus.cache_clear()
        with pytest.raises(ValueError, match="has no images"):
            load_image_corpus(str(tmp_path))

    def test_resolve_image_corpus_dataset_id_downloads_snapshot(
        self, corpus, monkeypatch
    ):
        calls = []

        def _snapshot_download(**kwargs):
            calls.append(kwargs)
            return str(corpus)

        monkeypatch.setattr("huggingface_hub.snapshot_download", _snapshot_download)
        assert resolve_image_corpus("some-org/some-corpus") == corpus
        assert resolve_image_corpus("some-org/some-corpus") == corpus
        assert calls == [{"repo_id": "some-org/some-corpus", "repo_type": "dataset"}]

    def test_build_image_choices_corpus_splits_size_weight_over_its_images(
        self, corpus
    ):
        choices, weights = build_image_choices(
            [((800, 600), 10.0), ((2560, 1440), 12.0), ((1920, 1080), 22.0)],
            "claude_code",
            str(corpus),
        )
        assert [(c.file, c.source, c.width, c.height, c.tokens) for c in choices] == [
            ("images/0000.png", (800, 600), 800, 600, 638),
            ("images/0001.png", (800, 600), 800, 600, 638),
            ("images/0002.png", (2560, 1440), 2000, 1125, 2952),
        ]
        assert weights == [5.0, 5.0, 12.0]

    def test_build_image_choices_corpus_outside_mix_drawn_uniformly(self, corpus):
        choices, weights = build_image_choices(
            [((1920, 1080), 22.0)], "codex", str(corpus)
        )
        assert [c.file for c in choices] == [f"images/{i:04d}.png" for i in range(4)]
        assert weights == [1.0] * 4
        assert [c.tokens for c in choices] == [570, 570, 4320, 360]

    def test_mark_corpus_placeholders_name_corpus_files(self, corpus):
        conversation = _long_conversation("conv", 20, 12_000)
        stats = mark_image_placeholders(
            [conversation],
            ratio=0.05,
            corpus=str(corpus),
            tokenizer=_WordTokenizer(),
        )
        specs = _placeholders([conversation])
        assert len(specs) == stats["images"] > 0
        assert set(stats["sizes"]) == {(800, 600), (2560, 1440)}
        by_file = {name: size for name, size in load_image_corpus(str(corpus))}
        for spec in specs:
            assert spec["corpus"] == str(corpus.resolve())
            assert set(spec) == {"width", "height", "tokens", "seed", "corpus", "file"}
            source = by_file[spec["file"]]
            expected = (2000, 1125, 2952) if source == (2560, 1440) else (800, 600, 638)
            assert (spec["width"], spec["height"], spec["tokens"]) == expected

    def test_materialize_corpus_image_same_size_sent_as_stored(self, corpus):
        spec = {"width": 800, "height": 600, "tokens": 638, "seed": 1, "corpus": str(corpus), "file": "images/0001.png"}  # fmt: skip
        message = {"role": "user", "content": [{"type": IMAGE_PLACEHOLDER_TYPE, IMAGE_PLACEHOLDER_TYPE: spec}]}  # fmt: skip
        url = materialize_image_placeholders(message)["content"][0]["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        assert (
            base64.b64decode(url.split(",", 1)[1])
            == (corpus / "images" / "0001.png").read_bytes()
        )

    def test_materialize_corpus_image_resized_to_sent_size(self, corpus):
        url = load_corpus_image(str(corpus), "images/0002.png", 2000, 1125)
        image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        assert image.format == "PNG"
        assert image.size == (2000, 1125)
        assert png_data_url_size(url) == (2000, 1125)


class TestExtraction:
    def test_extract_inputs_lists_png_data_url_image_sizes(self):
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {"type": "image_url", "image_url": {"url": render_placeholder_image(1, 448, 448)}},
                        {"type": "image_url", "image_url": {"url": render_placeholder_image(2, 896, 672)}},
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    ],
                }
            ]
        }  # fmt: skip
        result = extract_inputs(
            payload, {MediaType.TEXT: {"text"}, MediaType.IMAGE: {"image_url"}}
        )
        assert result.image_count == 3
        assert result.image_sizes == [(448, 448), (896, 672)]
        assert result.texts == ["hi"]

    def test_extract_inputs_text_only_payload_no_image_sizes(self):
        payload = {"messages": [{"role": "user", "content": "hi"}]}
        result = extract_inputs(
            payload, {MediaType.TEXT: {"text"}, MediaType.IMAGE: {"image_url"}}
        )
        assert result.image_sizes == []
