# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake web pages shown inside the browser scene."""

from __future__ import annotations

from canvas import SERIES, Canvas
from charts import plot_panel
from textgen import ADJECTIVES, LANGUAGES, NOUNS, TextGen, highlight

STATUSES = (("open", "ok"), ("blocked", "err"), ("review", "warn"), ("merged", "kw"))


def _site_header(c: Canvas, gen: TextGen, links: int = 4) -> int:
    """Logo, site name, nav links and a search box; returns the header height."""
    height = c.u(56)
    c.box(0, 0, c.w, height, fill="panel")
    c.box(c.u(20), c.u(16), c.u(44), c.u(40), fill="accent", radius=6)
    x = c.text(c.u(54), height / 2, gen.title(1, 2), 15, "bold", "fg", "lm")
    x += c.u(36)
    for _ in range(links):
        if x > c.w - c.u(360):
            break
        x = c.text(x, height / 2, gen.pick(NOUNS).title(), 13, "sans", "dim", "lm")
        x += c.u(26)
    if c.lw >= 700:
        left = c.w - c.u(300)
        c.box(
            left, c.u(13), c.w - c.u(70), c.u(43), fill="bg", outline="border", radius=8
        )
        c.text(left + c.u(12), height / 2, "Search", 12, "sans", "dim", "lm")
    c.dot(c.w - c.u(36), height / 2, 13, SERIES[gen.rng.randrange(len(SERIES))])
    c.hline(height - 1)
    return height


def _side_nav(c: Canvas, gen: TextGen) -> None:
    """Section headings with links; ``c`` is the nav pane."""
    y = c.u(22)
    active = gen.rng.randint(1, 8)
    row = 0
    while y < c.h:
        c.text(c.u(20), y, gen.pick(NOUNS).upper(), 10.5, "bold", "dim")
        y += c.u(26)
        for _ in range(gen.rng.randint(3, 6)):
            row += 1
            if row == active:
                c.box(
                    c.u(10),
                    y - c.u(5),
                    c.w - c.u(10),
                    y + c.u(22),
                    fill="sel",
                    radius=6,
                )
            ink = "accent" if row == active else "fg"
            c.text(c.u(20), y, gen.title(1, 3), 13, "sans", ink)
            y += c.u(29)
        y += c.u(14)
    c.vline(c.w - 1)


def _code_block(c: Canvas, gen: TextGen, x: int, y: int, width: int) -> int:
    lang = gen.pick(LANGUAGES)
    lines = gen.function(lang)[: gen.rng.randint(4, 9)]
    step, pad = c.u(20), c.u(14)
    bottom = y + pad * 2 + step * len(lines)
    c.box(x, y, x + width, bottom, fill="panel2", outline="border", radius=8)
    with c.pane(x + pad, y + pad, x + width - pad, bottom - pad, "panel2") as pane:
        for index, line in enumerate(lines):
            pane.segments(0, index * step, highlight(line, lang), 12.5)
    return bottom + c.u(22)


def _callout(c: Canvas, gen: TextGen, x: int, y: int, width: int) -> int:
    role = gen.pick(("accent", "warn", "ok"))
    lines = c.wrap(gen.sentence(14, 26), width - c.u(44), 13)
    bottom = y + c.u(24) + c.u(20) * len(lines)
    c.box(x, y, x + width, bottom, fill="panel", radius=6)
    c.box(x, y, x + c.u(4), bottom, fill=role)
    for index, line in enumerate(lines):
        c.text(x + c.u(22), y + c.u(12) + index * c.u(20), line, 13, "sans", "fg")
    return bottom + c.u(22)


def _bullets(c: Canvas, gen: TextGen, x: int, y: int, width: int) -> int:
    for _ in range(gen.rng.randint(3, 5)):
        c.dot(x + c.u(8), y + c.u(10), 2.5, "dim")
        y = c.paragraph(x + c.u(24), y, gen.sentence(6, 16), width - c.u(24), 14)
        y += c.u(4)
    return y + c.u(14)


def _article(c: Canvas, gen: TextGen) -> None:
    """Headings, paragraphs and blocks in one column; ``c`` is the pane."""
    x, width = c.u(40), min(c.w - c.u(80), c.u(820))
    crumbs = " / ".join(gen.pick(NOUNS).title() for _ in range(3))
    c.text(x, c.u(26), crumbs, 12, "sans", "dim")
    y = c.paragraph(x, c.u(52), gen.title(3, 5), width, 28, "fg", "bold", 1.3)
    y = c.paragraph(x, y + c.u(8), gen.sentence(18, 30), width, 16, "dim") + c.u(20)
    blocks = (_code_block, _callout, _bullets)
    while y < c.h:
        y = c.paragraph(x, y, gen.title(2, 4), width, 20, "fg", "bold", 1.4) + c.u(6)
        for _ in range(gen.rng.randint(1, 2)):
            y = c.paragraph(x, y, gen.sentence(24, 60), width, 14) + c.u(14)
        y = gen.rng.choice(blocks)(c, gen, x, y, width)


def _toc(c: Canvas, gen: TextGen) -> None:
    c.text(c.u(16), c.u(30), "On this page", 12, "bold", "fg")
    y = c.u(58)
    for index in range(gen.rng.randint(5, 10)):
        indent = c.u(16 + 12 * (index % 3 == 2))
        c.text(
            indent, y, gen.title(1, 3), 12, "sans", "accent" if index == 1 else "dim"
        )
        y += c.u(26)


def docs_page(c: Canvas, gen: TextGen) -> None:
    """Documentation layout: side nav, article, table of contents."""
    top = _site_header(c, gen)
    left = c.u(260) if c.lw >= 900 else 0
    right = c.w - (c.u(240) if c.lw >= 1300 else 0)
    if left:
        with c.pane(0, top, left, c.h, "panel") as pane:
            _side_nav(pane, gen)
    with c.pane(left, top, right, c.h) as pane:
        _article(pane, gen)
    if right < c.w:
        with c.pane(right, top, c.w, c.h) as pane:
            _toc(pane, gen)


def _stat_cards(c: Canvas, gen: TextGen, x: int, y: int, width: int) -> int:
    count = 4 if c.lw >= 900 else 2
    gap, height = c.u(16), c.u(96)
    card = (width - gap * (count - 1)) / count
    for index in range(count):
        left = x + index * (card + gap)
        c.box(
            left, y, left + card, y + height, fill="panel", outline="border", radius=8
        )
        c.text(left + c.u(16), y + c.u(14), gen.title(1, 2), 12, "sans", "dim")
        value = f"{gen.rng.uniform(1, 990):,.1f}{gen.pick(('', 'k', '%', ' ms'))}"
        c.text(left + c.u(16), y + c.u(38), value, 24, "bold", "fg")
        up = gen.rng.random() < 0.6
        delta = f"{'+' if up else '-'}{gen.rng.uniform(0.2, 18):.1f}%"
        c.text(left + c.u(16), y + c.u(72), delta, 11, "bold", "ok" if up else "err")
    return y + height + gap


def _table(c: Canvas, gen: TextGen, x: int, y: int, width: int) -> None:
    """Rows of id, title, status badge, owner initials and numbers."""
    rng = gen.rng
    row_h = c.u(40)
    columns = (0.0, 0.11, 0.52, 0.66, 0.8)
    heads = ("ID", "Title", "Status", "Owner", "Updated")
    c.box(x, y, x + width, y + row_h, fill="panel")
    for share, head in zip(columns, heads, strict=True):
        c.text(
            x + c.u(16) + width * share, y + row_h / 2, head, 11.5, "bold", "dim", "lm"
        )
    y += row_h
    while y < c.h:
        mid = y + row_h / 2
        c.text(
            x + c.u(16), mid, f"#{rng.randint(100, 9999)}", 12.5, "mono", "dim", "lm"
        )
        title = f"{gen.title(2, 4)} {gen.pick(ADJECTIVES)} {gen.pick(NOUNS)}"
        c.text(x + c.u(16) + width * columns[1], mid, title, 13, "sans", "fg", "lm")
        label, role = STATUSES[rng.randrange(len(STATUSES))]
        c.badge(x + c.u(16) + width * columns[2], mid - c.u(10), label, role)
        cx = x + c.u(28) + width * columns[3]
        c.dot(cx, mid, 12, SERIES[rng.randrange(len(SERIES))])
        initials = "".join(rng.choice("ABCDEFGHJKLMNPRSTVW") for _ in range(2))
        c.text(cx, mid, initials, 9.5, "bold", "#ffffff", "mm")
        ago = f"{rng.randint(1, 59)} {gen.pick(('min', 'h', 'd'))} ago"
        c.text(x + c.u(16) + width * columns[4], mid, ago, 12.5, "sans", "dim", "lm")
        y += row_h
        c.hline(y - 1, x, x + width)


def _page_title(c: Canvas, gen: TextGen, x: int, y: int, right: int) -> int:
    c.text(x, y, gen.title(2, 3), 22, "bold", "fg")
    if c.lw >= 600:
        edge = c.button(right - c.w, y, "New " + gen.pick(NOUNS), primary=True)
        c.button(edge - c.u(12) - c.w, y, "Last 7 days")
    return y + c.u(52)


def dashboard_page(c: Canvas, gen: TextGen) -> None:
    """Metric cards, two charts and a table."""
    top = _site_header(c, gen, 3)
    pad = c.u(28)
    width = c.w - 2 * pad
    y = _page_title(c, gen, pad, top + c.u(24), c.w - pad)
    y = _stat_cards(c, gen, pad, y, width)
    chart_h = min(c.u(300), max(c.u(150), (c.h - y) // 2))
    gap = c.u(16)
    if c.lw >= 900:
        split = pad + (width - gap) * 0.6
        plot_panel(c, gen, (pad, y, round(split), y + chart_h))
        plot_panel(c, gen, (round(split + gap), y, c.w - pad, y + chart_h))
    else:
        plot_panel(c, gen, (pad, y, c.w - pad, y + chart_h))
    _table(c, gen, pad, y + chart_h + gap, width)


def table_page(c: Canvas, gen: TextGen) -> None:
    """A tracker-style list with filter pills."""
    top = _site_header(c, gen)
    pad = c.u(28)
    y = _page_title(c, gen, pad, top + c.u(24), c.w - pad)
    x = pad
    for index in range(gen.rng.randint(3, 6)):
        if x > c.w - c.u(160):
            break
        label = f"{gen.pick(NOUNS)}: {gen.pick(ADJECTIVES)}"
        x = c.button(x, y, label, primary=index == 0, size=12) + c.u(10)
    _table(c, gen, pad, y + c.u(50), c.w - 2 * pad)


def _field(c: Canvas, gen: TextGen, x: int, y: int, width: int) -> int:
    rng = gen.rng
    c.text(x, y, gen.title(1, 3), 13, "bold", "fg")
    c.text(x, y + c.u(22), gen.sentence(5, 11), 12, "sans", "dim")
    top = y + c.u(48)
    kind = rng.randrange(3)
    if kind == 0:
        on = rng.random() < 0.5
        c.box(
            x,
            top,
            x + c.u(44),
            top + c.u(24),
            fill="accent" if on else "panel2",
            radius=12,
        )
        c.dot(x + c.u(32 if on else 12), top + c.u(12), 9, "#ffffff")
        return top + c.u(50)
    c.box(x, top, x + width, top + c.u(38), fill="bg", outline="border", radius=6)
    value = gen.ident("kebab") if kind == 1 else str(rng.randint(1, 4096))
    c.text(x + c.u(12), top + c.u(19), value, 13, "mono", "fg", "lm")
    if kind == 2:
        c.text(x + width - c.u(16), top + c.u(19), "\u25be", 12, "sans", "dim", "mm")
    return top + c.u(64)


def form_page(c: Canvas, gen: TextGen) -> None:
    """A settings form: labelled inputs, toggles and save buttons."""
    top = _site_header(c, gen, 3)
    left = c.u(260) if c.lw >= 900 else 0
    if left:
        with c.pane(0, top, left, c.h, "panel") as pane:
            _side_nav(pane, gen)
    x = left + c.u(40)
    width = min(c.w - x - c.u(40), c.u(620))
    y = top + c.u(30)
    c.text(x, y, gen.title(2, 3) + " settings", 24, "bold", "fg")
    y += c.u(60)
    while y < c.h - c.u(150):
        y = _field(c, gen, x, y, width)
    edge = c.button(x, y + c.u(10), "Save changes", primary=True)
    c.button(edge + c.u(12), y + c.u(10), "Cancel")


PAGES = (docs_page, docs_page, dashboard_page, table_page, form_page)
