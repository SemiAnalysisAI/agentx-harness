# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drawing surface, colour themes and fonts for the synthetic screenshots."""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

Color = str | tuple[int, int, int]

THEMES: dict[str, dict[str, str]] = {
    "dusk": {
        "bg": "#1e2230",
        "panel": "#171a25",
        "panel2": "#262b3c",
        "border": "#333a50",
        "fg": "#d5d9e6",
        "dim": "#7f879c",
        "accent": "#5b9cf5",
        "kw": "#c58af0",
        "str": "#9ccf7a",
        "num": "#e5a35c",
        "comment": "#667089",
        "func": "#6cb6ff",
        "type": "#56c8c0",
        "sel": "#2f3b5c",
        "line": "#252a3b",
        "add": "#1f3a2b",
        "rem": "#472630",
        "ok": "#5fcf80",
        "err": "#f0616d",
        "warn": "#e8b454",
        "onaccent": "#ffffff",
    },
    "ink": {
        "bg": "#0f1115",
        "panel": "#16181d",
        "panel2": "#1f2229",
        "border": "#2a2e37",
        "fg": "#c9ced8",
        "dim": "#6e7584",
        "accent": "#3fb6a8",
        "kw": "#e0708c",
        "str": "#d9b56a",
        "num": "#b79cf2",
        "comment": "#59606e",
        "func": "#7cc4f0",
        "type": "#86d19a",
        "sel": "#243540",
        "line": "#171a20",
        "add": "#17301f",
        "rem": "#3d1d24",
        "ok": "#6ccf7c",
        "err": "#ef5f6b",
        "warn": "#e3b341",
        "onaccent": "#0f1115",
    },
    "paper": {
        "bg": "#ffffff",
        "panel": "#f3f4f7",
        "panel2": "#e8eaf0",
        "border": "#d3d7e0",
        "fg": "#24272e",
        "dim": "#7a8090",
        "accent": "#2f6fde",
        "kw": "#a23bbf",
        "str": "#2b8a3e",
        "num": "#b5621b",
        "comment": "#8a909c",
        "func": "#1f62c9",
        "type": "#0f8a84",
        "sel": "#d6e4fb",
        "line": "#f4f6fb",
        "add": "#dff5e4",
        "rem": "#fde2e5",
        "ok": "#218a45",
        "err": "#d43545",
        "warn": "#b57b12",
        "onaccent": "#ffffff",
    },
    "sand": {
        "bg": "#fbf7ee",
        "panel": "#f1ebdd",
        "panel2": "#e6dfcd",
        "border": "#d2c9b3",
        "fg": "#3b3a36",
        "dim": "#8b8778",
        "accent": "#b3541e",
        "kw": "#8f3f71",
        "str": "#5c7a1f",
        "num": "#a8621a",
        "comment": "#9a9583",
        "func": "#1f6f8b",
        "type": "#3d7a5a",
        "sel": "#eadfbe",
        "line": "#f5efe0",
        "add": "#e2efd0",
        "rem": "#f6dcd3",
        "ok": "#4d7a1f",
        "err": "#bf3b2b",
        "warn": "#a8741a",
        "onaccent": "#ffffff",
    },
}
DARK_THEMES = ("dusk", "ink")
LIGHT_THEMES = ("paper", "sand")
SERIES = ("#4c8df6", "#f08a4b", "#45b97c", "#c468d8", "#e2596b", "#3fb8c9")

_FONT_FILES = {
    "sans": "DejaVuSans.ttf",
    "bold": "DejaVuSans-Bold.ttf",
    "mono": "DejaVuSansMono.ttf",
    "monobold": "DejaVuSansMono-Bold.ttf",
}


def font_dir() -> Path:
    """Directory of the DejaVu fonts that ship with matplotlib."""
    import matplotlib

    return Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def font_files() -> dict[str, Path]:
    """Font role -> TTF path."""
    return {role: font_dir() / name for role, name in _FONT_FILES.items()}


@lru_cache(maxsize=256)
def _font(kind: str, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_dir() / _FONT_FILES[kind]), px)


class Canvas:
    """An RGB image plus the theme, scale and RNG a scene draws with.

    ``scale`` is the device pixel ratio: scene code works in logical units and
    converts with ``u()``, so a Retina-sized capture gets 2x text and chrome.
    """

    def __init__(
        self,
        width: int,
        height: int,
        scale: float,
        theme: str,
        rng: random.Random,
        fill: Color = "bg",
    ) -> None:
        self.w, self.h = max(1, width), max(1, height)
        self.scale = scale
        self.theme_name = theme
        self.theme = THEMES[theme]
        self.rng = rng
        self.img = Image.new("RGB", (self.w, self.h), self.color(fill))
        self.draw = ImageDraw.Draw(self.img)

    @property
    def lw(self) -> float:
        """Width in logical units."""
        return self.w / self.scale

    @property
    def lh(self) -> float:
        """Height in logical units."""
        return self.h / self.scale

    def u(self, value: float) -> int:
        """Logical units to pixels."""
        return round(value * self.scale)

    def color(self, value: Color) -> Color:
        return self.theme.get(value, value) if isinstance(value, str) else value

    def font(self, kind: str, size: float) -> ImageFont.FreeTypeFont:
        return _font(kind, max(6, self.u(size)))

    def text_width(self, text: str, size: float = 13, kind: str = "sans") -> int:
        return round(self.font(kind, size).getlength(text))

    def text(
        self,
        x: float,
        y: float,
        text: str,
        size: float = 13,
        kind: str = "sans",
        fill: Color = "fg",
        anchor: str = "la",
    ) -> int:
        """Draw one line; returns the x just past it (for ``la`` anchors)."""
        font = self.font(kind, size)
        self.draw.text(
            (round(x), round(y)), text, font=font, fill=self.color(fill), anchor=anchor
        )
        return round(x + font.getlength(text))

    def segments(
        self,
        x: float,
        y: float,
        parts: list[tuple[str, str]],
        size: float = 13,
        kind: str = "mono",
    ) -> int:
        """Draw ``(text, colour role)`` parts left to right on one line."""
        for text, role in parts:
            if x >= self.w:
                break
            x = self.text(x, y, text, size, kind, role)
        return round(x)

    def box(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        fill: Color | None = None,
        outline: Color | None = None,
        radius: float = 0,
        width: float = 1,
    ) -> None:
        x0, y0, x1, y1 = round(x0), round(y0), round(x1), round(y1)
        if x1 <= x0 or y1 <= y0:
            return
        self.draw.rounded_rectangle(
            (x0, y0, x1 - 1, y1 - 1),
            radius=min(self.u(radius), (x1 - x0) // 2, (y1 - y0) // 2),
            fill=None if fill is None else self.color(fill),
            outline=None if outline is None else self.color(outline),
            width=max(1, self.u(width)),
        )

    def dot(self, cx: float, cy: float, radius: float, fill: Color) -> None:
        r = self.u(radius)
        self.draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=self.color(fill))

    def hline(self, y: float, x0: float = 0, x1: float | None = None) -> None:
        end = self.w if x1 is None else x1
        self.box(x0, y, end, y + max(1, self.u(1)), fill="border")

    def vline(self, x: float, y0: float = 0, y1: float | None = None) -> None:
        end = self.h if y1 is None else y1
        self.box(x, y0, x + max(1, self.u(1)), end, fill="border")

    def wrap(
        self, text: str, width: float, size: float = 13, kind: str = "sans"
    ) -> list[str]:
        """Greedy word wrap to ``width`` pixels."""
        font = self.font(kind, size)
        lines: list[str] = []
        current = ""
        for word in text.split():
            trial = f"{current} {word}" if current else word
            if current and font.getlength(trial) > width:
                lines.append(current)
                current = word
            else:
                current = trial
        if current:
            lines.append(current)
        return lines

    def paragraph(
        self,
        x: float,
        y: float,
        text: str,
        width: float,
        size: float = 13,
        fill: Color = "fg",
        kind: str = "sans",
        leading: float = 1.55,
    ) -> int:
        """Draw wrapped text; returns the y below the last line."""
        step = self.u(size * leading)
        for line in self.wrap(text, width, size, kind):
            if y > self.h:
                break
            self.text(x, y, line, size, kind, fill)
            y += step
        return round(y)

    @contextmanager
    def pane(
        self, x0: float, y0: float, x1: float, y1: float, fill: Color = "bg"
    ) -> Iterator[Canvas]:
        """A clipped sub-canvas with local coordinates, pasted back on exit."""
        left, top = round(x0), round(y0)
        sub = Canvas(
            round(x1) - left,
            round(y1) - top,
            self.scale,
            self.theme_name,
            self.rng,
            fill,
        )
        yield sub
        self.img.paste(sub.img, (left, top))

    def dim(self, amount: float = 0.45) -> None:
        """Darken the whole canvas, as a modal backdrop does."""
        self.img = Image.blend(self.img, Image.new("RGB", self.img.size, 0), amount)
        self.draw = ImageDraw.Draw(self.img)

    def button(
        self,
        x: float,
        y: float,
        label: str,
        primary: bool = False,
        size: float = 13,
        fill: Color | None = None,
    ) -> int:
        """Draw a button; returns its far edge.

        A positive ``x`` is the left edge and the right edge is returned. A
        negative ``x`` places the right edge that far from the canvas's right
        side and the left edge is returned, so buttons can stack leftwards.
        """
        pad, height = self.u(14), self.u(size * 2.3)
        width = self.text_width(label, size, "sans") + 2 * pad
        from_right = x < 0
        if from_right:
            x = self.w + x - width
        face = fill or ("accent" if primary else "panel2")
        self.box(x, y, x + width, y + height, fill=face, radius=6)
        if not primary and fill is None:
            self.box(x, y, x + width, y + height, outline="border", radius=6)
        ink = "onaccent" if primary or fill else "fg"
        self.text(x + width / 2, y + height / 2, label, size, "sans", ink, "mm")
        return round(x if from_right else x + width)

    def badge(
        self, x: float, y: float, label: str, fill: Color, size: float = 11
    ) -> int:
        """Draw a pill label; returns its right edge."""
        pad, height = self.u(8), self.u(size * 1.8)
        width = self.text_width(label, size, "bold") + 2 * pad
        self.box(x, y, x + width, y + height, fill=fill, radius=size)
        self.text(x + width / 2, y + height / 2, label, size, "bold", "#ffffff", "mm")
        return round(x + width)
