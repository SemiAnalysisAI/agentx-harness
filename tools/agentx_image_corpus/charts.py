# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chart panels drawn from seeded random data."""

from __future__ import annotations

from canvas import SERIES, Canvas, Color
from PIL import ImageColor
from textgen import NOUNS, TextGen

CHART_KINDS = ("line", "area", "bar", "stacked", "scatter", "heatmap")
Rect = tuple[int, int, int, int]


def mix(c: Canvas, first: Color, second: Color, amount: float) -> tuple[int, int, int]:
    """Blend ``amount`` of ``second`` into ``first``."""
    a = ImageColor.getrgb(c.color(first)) if isinstance(first, str) else first
    b = ImageColor.getrgb(c.color(second)) if isinstance(second, str) else second
    return tuple(round(x + (y - x) * amount) for x, y in zip(a, b, strict=True))


def _walk(gen: TextGen, count: int) -> list[float]:
    """A random walk scaled into 0.08..0.95."""
    rng = gen.rng
    value, values = rng.random(), []
    drift = rng.uniform(-0.02, 0.04)
    for _ in range(count):
        value += drift + rng.gauss(0, 0.07)
        values.append(value)
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    return [0.08 + 0.87 * (v - low) / span for v in values]


def _axes(c: Canvas, gen: TextGen, rect: Rect, x_labels: int) -> Rect:
    """Draw gridlines and tick labels; return the plotting area."""
    x0, y0, x1, y1 = rect
    left, bottom = x0 + c.u(46), y1 - c.u(24)
    top_value = gen.rng.choice((1, 5, 20, 80, 250, 1200, 4000))
    for i in range(5):
        y = bottom - (bottom - y0) * i / 4
        c.box(left, y, x1, y + max(1, c.u(1)), fill="border")
        label = f"{top_value * i / 4:g}"
        c.text(left - c.u(8), y, label, 10, "sans", "dim", "rm")
    for i in range(x_labels):
        x = left + (x1 - left) * (i + 0.5) / x_labels
        c.text(x, bottom + c.u(6), gen.pick(NOUNS), 10, "sans", "dim", "ma")
    return left, y0, x1, bottom


def _points(values: list[float], area: Rect) -> list[tuple[float, float]]:
    x0, y0, x1, y1 = area
    step = (x1 - x0) / max(1, len(values) - 1)
    return [(x0 + i * step, y1 - v * (y1 - y0)) for i, v in enumerate(values)]


def _line(c: Canvas, gen: TextGen, area: Rect, filled: bool) -> int:
    count = gen.rng.randint(2, 4)
    samples = gen.rng.randint(24, 72)
    for index in range(count):
        points = _points(_walk(gen, samples), area)
        color = SERIES[index % len(SERIES)]
        if filled:
            floor = [(points[-1][0], area[3]), (points[0][0], area[3])]
            c.draw.polygon(points + floor, fill=mix(c, "panel", color, 0.22))
        c.draw.line(points, fill=color, width=max(2, c.u(2)), joint="curve")
    return count


def _bars(c: Canvas, gen: TextGen, area: Rect, stacked: bool) -> int:
    x0, y0, x1, y1 = area
    rng = gen.rng
    groups = rng.randint(6, 14)
    series = rng.randint(2, 4) if stacked else rng.randint(1, 3)
    slot = (x1 - x0) / groups
    for group in range(groups):
        left = x0 + slot * (group + 0.18)
        width = slot * 0.64
        base = y1
        for index in range(series):
            share = rng.uniform(0.1, 0.9 / series if stacked else 0.92)
            height = share * (y1 - y0)
            color = SERIES[index % len(SERIES)]
            if stacked:
                c.box(left, base - height, left + width, base, fill=color)
                base -= height
            else:
                bar = width / series
                c.box(
                    left + bar * index,
                    y1 - height,
                    left + bar * (index + 0.9),
                    y1,
                    fill=color,
                )
    return series


def _scatter(c: Canvas, gen: TextGen, area: Rect) -> int:
    x0, y0, x1, y1 = area
    rng = gen.rng
    clusters = rng.randint(2, 3)
    for index in range(clusters):
        cx, cy = rng.uniform(0.25, 0.75), rng.uniform(0.25, 0.75)
        for _ in range(rng.randint(40, 110)):
            px = min(0.98, max(0.02, rng.gauss(cx, 0.12)))
            py = min(0.98, max(0.02, rng.gauss(cy, 0.12)))
            c.dot(
                x0 + px * (x1 - x0),
                y1 - py * (y1 - y0),
                2.5,
                SERIES[index % len(SERIES)],
            )
    return clusters


def _heatmap(c: Canvas, gen: TextGen, area: Rect) -> int:
    x0, y0, x1, y1 = area
    rng = gen.rng
    rows, cols = rng.randint(5, 9), rng.randint(10, 22)
    color = SERIES[rng.randrange(len(SERIES))]
    gap = max(1, c.u(2))
    for row in range(rows):
        for col in range(cols):
            level = rng.randint(0, 7) / 7
            c.box(
                x0 + (x1 - x0) * col / cols + gap,
                y0 + (y1 - y0) * row / rows + gap,
                x0 + (x1 - x0) * (col + 1) / cols,
                y0 + (y1 - y0) * (row + 1) / rows,
                fill=mix(c, "panel2", color, level),
                radius=2,
            )
    return 0


def _legend(c: Canvas, gen: TextGen, x: float, y: float, count: int) -> None:
    for index in range(count):
        c.dot(x + c.u(5), y + c.u(7), 4, SERIES[index % len(SERIES)])
        x = c.text(x + c.u(14), y, gen.pick(NOUNS), 11, "sans", "dim") + c.u(14)


def plot_panel(
    c: Canvas, gen: TextGen, rect: Rect, kind: str = "", fill: Color = "panel"
) -> None:
    """Draw one titled chart card inside ``rect``."""
    x0, y0, x1, y1 = rect
    kind = kind or gen.pick(CHART_KINDS)
    c.box(x0, y0, x1, y1, fill=fill, outline="border", radius=8)
    pad = c.u(14)
    c.text(x0 + pad, y0 + pad, gen.title(2, 3), 13, "bold", "fg")
    inner = (x0 + pad, y0 + pad + c.u(46), x1 - pad, y1 - pad)
    if inner[2] - inner[0] < c.u(120) or inner[3] - inner[1] < c.u(70):
        return
    area = _axes(c, gen, inner, 6 if kind in ("bar", "stacked") else 5)
    if kind in ("line", "area"):
        count = _line(c, gen, area, kind == "area")
    elif kind in ("bar", "stacked"):
        count = _bars(c, gen, area, kind == "stacked")
    elif kind == "scatter":
        count = _scatter(c, gen, area)
    else:
        count = _heatmap(c, gen, area)
    _legend(c, gen, x0 + pad, y0 + pad + c.u(22), count)
