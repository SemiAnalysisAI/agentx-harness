# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Six kinds of synthetic screenshot: editor, terminal, browser, diff, dialog, chart.

``render(kind, width, height, seed)`` is a pure function of its arguments
(for a fixed Pillow build and font files).
"""

from __future__ import annotations

import random
from collections.abc import Callable

from canvas import DARK_THEMES, LIGHT_THEMES, THEMES, Canvas
from charts import plot_panel
from pages import PAGES
from PIL import Image
from textgen import ERRORS, LANGUAGES, NOUNS, VERBS, Segment, TextGen, highlight

KIND_WEIGHTS = {
    "ide": 25,
    "terminal": 20,
    "browser": 20,
    "diff": 15,
    "dialog": 10,
    "chart": 10,
}
KINDS = tuple(KIND_WEIGHTS)
_LIGHTS = ("#ee6a5f", "#f5bd4f", "#61c454")
Lines = list[list[Segment]]


def _titlebar(c: Canvas, title: str) -> int:
    """Window title bar with controls; returns its height."""
    height = c.u(30)
    c.box(0, 0, c.w, height, fill="panel")
    if c.rng.random() < 0.6:
        for index, color in enumerate(_LIGHTS):
            c.dot(c.u(18 + 20 * index), height / 2, 6, color)
    else:
        for index, glyph in enumerate(("\u2013", "\u25a1", "\u00d7")):
            c.text(
                c.w - c.u(96 - 34 * index), height / 2, glyph, 13, "sans", "dim", "mm"
            )
    c.text(c.w / 2, height / 2, title, 12, "sans", "dim", "mm")
    c.hline(height - 1)
    return height


def _tab_strip(c: Canvas, names: list[str], active: int = 0) -> None:
    """Tabs across pane ``c``."""
    x = 0
    for index, name in enumerate(names):
        width = c.text_width(name, 12) + c.u(46)
        if x + width > c.w:
            break
        on = index == active
        c.box(x, 0, x + width, c.h, fill="bg" if on else "panel")
        if on:
            c.box(x, 0, x + width, c.u(2), fill="accent")
        c.text(x + c.u(14), c.h / 2, name, 12, "sans", "fg" if on else "dim", "lm")
        c.text(x + width - c.u(16), c.h / 2, "\u00d7", 12, "sans", "dim", "mm")
        c.vline(x + width - 1)
        x += width
    c.hline(c.h - 1, x)


# --- editor -----------------------------------------------------------------


def _activity_bar(c: Canvas) -> None:
    active = c.rng.randrange(4)
    for index in range(6):
        y = c.u(14 + 46 * index) if index < 4 else c.h - c.u(46 * (6 - index))
        ink = "fg" if index == active else "dim"
        c.box(c.u(14), y, c.u(34), y + c.u(20), outline=ink, radius=4, width=1.5)
        if index == active:
            c.box(0, y - c.u(6), c.u(2), y + c.u(26), fill="accent")
    c.vline(c.w - 1)


def _file_tree(c: Canvas, gen: TextGen, lang: str) -> None:
    rng = c.rng
    c.text(c.u(14), c.u(12), "EXPLORER", 10.5, "bold", "dim")
    y, depth, row_h = c.u(38), 0, c.u(24)
    active = rng.randint(3, 14)
    row = 0
    while y < c.h:
        row += 1
        is_dir = rng.random() < 0.3
        x = c.u(14 + 14 * depth)
        if row == active and not is_dir:
            c.box(0, y, c.w, y + row_h, fill="sel")
        if is_dir:
            c.text(x, y + row_h / 2, "\u25be", 11, "sans", "dim", "lm")
            c.text(
                x + c.u(16), y + row_h / 2, gen.pick(NOUNS), 12.5, "sans", "fg", "lm"
            )
            depth = min(3, depth + 1)
        else:
            ext = lang if rng.random() < 0.7 else gen.pick(("md", "toml", "json"))
            dot = gen.pick(("func", "str", "num", "type"))
            c.box(x, y + c.u(8), x + c.u(8), y + c.u(16), fill=dot, radius=2)
            name = f"{gen.ident(parts=2)}.{ext}"
            c.text(x + c.u(16), y + row_h / 2, name, 12.5, "sans", "fg", "lm")
            depth = max(0, depth - (rng.random() < 0.25))
        y += row_h
    c.vline(c.w - 1)


def _minimap(c: Canvas, lines: list[str]) -> None:
    left, step = c.w - c.u(92), max(2, c.u(3))
    c.vline(left - c.u(8))
    for index, line in enumerate(lines * 3):
        y = c.u(6) + index * step
        if y > c.h or not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        c.box(
            left + c.u(indent),
            y,
            left + c.u(min(84, indent + len(line.strip()) * 1.2)),
            y + max(1, c.u(1.5)),
            fill="comment",
        )


def _code_pane(c: Canvas, gen: TextGen, lang: str, size: float = 13) -> None:
    """Line numbers and highlighted source filling pane ``c``."""
    rng = c.rng
    line_h = c.u(size * 1.6)
    rows = c.h // line_h + 1
    gutter = c.u(62)
    first = rng.randint(1, 600)
    lines = gen.source(lang, rows)
    current = rng.randrange(rows)
    flagged = set(rng.sample(range(rows), k=min(rows, rng.randint(0, 2))))
    for index, line in enumerate(lines):
        y = c.u(6) + index * line_h
        if index == current:
            c.box(0, y - c.u(2), c.w, y - c.u(2) + line_h, fill="line")
        ink = "fg" if index == current else "dim"
        c.text(gutter - c.u(18), y, str(first + index), size - 1, "mono", ink, "ra")
        end = c.segments(gutter, y, highlight(line, lang), size)
        if index in flagged and line.strip():
            start = gutter + c.text_width(
                line[: len(line) - len(line.lstrip())], size, "mono"
            )
            c.box(start, y + line_h - c.u(5), end, y + line_h - c.u(3), fill="err")
            c.dot(c.u(10), y + line_h / 2 - c.u(2), 3.5, "err")
    if c.lw >= 700:
        _minimap(c, lines)


def _status_bar(c: Canvas, gen: TextGen, lang: str) -> None:
    mid = c.h / 2
    branch = f"\u2387 {gen.pick(('main', 'dev', 'feat/' + gen.ident('kebab', 2)))}"
    x = c.text(c.u(12), mid, branch, 11.5, "sans", "onaccent", "lm")
    counts = f"\u2297 {c.rng.randint(0, 4)}  \u26a0 {c.rng.randint(0, 9)}"
    c.text(x + c.u(22), mid, counts, 11.5, "sans", "onaccent", "lm")
    right = f"Ln {c.rng.randint(1, 900)}, Col {c.rng.randint(1, 80)}   UTF-8   {lang}"
    c.text(c.w - c.u(12), mid, right, 11.5, "sans", "onaccent", "rm")


def draw_ide(c: Canvas, gen: TextGen) -> None:
    """Editor window: file tree, tabs, source, optional terminal panel."""
    lang = gen.pick(LANGUAGES)
    names = [f"{gen.ident(parts=2)}.{lang}" for _ in range(c.rng.randint(2, 6))]
    top = _titlebar(c, f"{names[0]} \u2014 {gen.ident('kebab', 2)}")
    bottom = c.h - c.u(24)
    x = 0
    if c.lw >= 900:
        with c.pane(0, top, c.u(48), bottom, "panel") as pane:
            _activity_bar(pane)
        x = c.u(48 + c.rng.choice((220, 250, 280)))
        with c.pane(c.u(48), top, x, bottom, "panel") as pane:
            _file_tree(pane, gen, lang)
    code_bottom = bottom
    if c.lh >= 560 and c.rng.random() < 0.6:
        code_bottom = round(top + (bottom - top) * c.rng.uniform(0.6, 0.74))
        with c.pane(x, code_bottom, c.w, bottom, "panel") as pane:
            pane.hline(0)
            head = [("PROBLEMS", "dim"), ("   OUTPUT", "dim"), ("   TERMINAL", "fg")]
            pane.segments(pane.u(14), pane.u(10), head, 10.5, "bold")
            with pane.pane(0, pane.u(34), pane.w, pane.h, "panel") as inner:
                _terminal_pane(inner, gen, 12.5)
    tabs_bottom = top + c.u(36)
    with c.pane(x, top, c.w, tabs_bottom, "panel") as pane:
        _tab_strip(pane, names)
    with c.pane(x, tabs_bottom, c.w, code_bottom) as pane:
        _code_pane(pane, gen, lang)
    with c.pane(0, bottom, c.w, c.h, "accent") as pane:
        _status_bar(pane, gen, lang)


# --- terminal ---------------------------------------------------------------


def _block_tests(gen: TextGen) -> tuple[str, Lines]:
    rng = gen.rng
    lang = gen.pick(("py", "go", "rs"))
    lines: Lines = [[(f"collected {rng.randint(12, 480)} items", "fg")], []]
    failed = 0
    for _ in range(rng.randint(3, 9)):
        marks = "".join(
            "F" if rng.random() < 0.06 else "." for _ in range(rng.randint(4, 30))
        )
        failed += marks.count("F")
        lines.append(
            [
                (gen.path(lang).replace("src/", "tests/") + " ", "fg"),
                (marks, "err" if "F" in marks else "ok"),
                (f"  [{rng.randint(1, 100):3d}%]", "dim"),
            ]
        )
    took = f"in {rng.uniform(0.4, 90):.2f}s"
    summary = f"{failed} failed, {rng.randint(20, 400)} passed {took}"
    lines += [[], [(f"===== {summary} =====", "err" if failed else "ok")]]
    return f"pytest -q tests/{gen.pick(NOUNS)}", lines


def _block_log(gen: TextGen) -> tuple[str, Lines]:
    roles = {"ERROR": "err", "WARN": "warn", "DEBUG": "dim"}
    lines: Lines = []
    for _ in range(gen.rng.randint(5, 16)):
        line = gen.log_line()
        stamp, level, rest = line[:12], line[13:18], line[18:]
        role = roles.get(level.strip(), "ok")
        lines.append([(stamp + " ", "dim"), (level, role), (rest, "fg")])
    return f"tail -n 40 logs/{gen.ident('kebab', 2)}.log", lines


def _block_trace(gen: TextGen) -> tuple[str, Lines]:
    stack = gen.stack("py", gen.rng.randint(3, 6))
    lines: Lines = [[(line, "fg")] for line in stack[:-1]]
    lines.append([(stack[-1], "err")])
    return f"python -m {gen.pick(NOUNS)}.{gen.ident(parts=2)}", lines


def _block_listing(gen: TextGen) -> tuple[str, Lines]:
    rng = gen.rng
    lines: Lines = [[(f"total {rng.randint(8, 900)}", "fg")]]
    for _ in range(rng.randint(4, 12)):
        is_dir = rng.random() < 0.35
        mode = "drwxr-xr-x" if is_dir else "-rw-r--r--"
        meta = (
            f"{mode} {rng.randint(1, 9):2d} dev dev {rng.randint(64, 99999):6d} "
            f"{gen.pick(('Jan', 'Mar', 'Jun', 'Sep', 'Nov'))} {rng.randint(1, 28):2d} "
            f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d} "
        )
        name = gen.pick(NOUNS) if is_dir else gen.path().rsplit("/", 1)[-1]
        lines.append([(meta, "fg"), (name, "accent" if is_dir else "fg")])
    return "ls -la", lines


def _block_status(gen: TextGen) -> tuple[str, Lines]:
    rng = gen.rng
    lines: Lines = [
        [(f"On branch feat/{gen.ident('kebab', 2)}", "fg")],
        [("Changes not staged for commit:", "fg")],
    ]
    lines += [
        [(f"\tmodified:   {gen.path()}", "err")] for _ in range(rng.randint(1, 6))
    ]
    lines += [[], [("Untracked files:", "fg")]]
    lines += [[(f"\t{gen.path()}", "err")] for _ in range(rng.randint(1, 3))]
    return "git status", lines


def _block_build(gen: TextGen) -> tuple[str, Lines]:
    rng = gen.rng
    lines: Lines = []
    for _ in range(rng.randint(3, 9)):
        version = f"v{rng.randint(0, 3)}.{rng.randint(0, 20)}.{rng.randint(0, 9)}"
        lines.append(
            [("   Compiling ", "ok"), (f"{gen.ident('kebab', 2)} {version}", "fg")]
        )
    for _ in range(rng.randint(0, 2)):
        lines.append([("warning", "warn"), (f": unused variable `{gen.var()}`", "fg")])
        where = f"{gen.path('rs')}:{rng.randint(1, 400)}:{rng.randint(1, 60)}"
        lines.append([("  --> ", "accent"), (where, "fg")])
    took = f"target(s) in {rng.uniform(0.5, 80):.2f}s"
    lines.append([("    Finished ", "ok"), (f"dev [unoptimized] {took}", "fg")])
    return "cargo build", lines


_BLOCKS = (
    _block_tests,
    _block_log,
    _block_trace,
    _block_listing,
    _block_status,
    _block_build,
)


def _terminal_lines(gen: TextGen, rows: int) -> Lines:
    host = f"dev@box-{gen.rng.randint(1, 64):02d}"
    cwd = f"~/work/{gen.ident('kebab', 2)}"
    lines: Lines = []
    while len(lines) < rows:
        command, output = gen.rng.choice(_BLOCKS)(gen)
        prompt = [(host, "ok"), (":", "dim"), (cwd, "accent"), ("$ ", "dim")]
        lines += [[*prompt, (command, "fg")], *output]
    return lines[-rows:] if gen.rng.random() < 0.5 else lines[:rows]


def _terminal_pane(c: Canvas, gen: TextGen, size: float = 13) -> None:
    line_h = c.u(size * 1.5)
    rows = max(1, (c.h - c.u(10)) // line_h)
    for index, line in enumerate(_terminal_lines(gen, rows)):
        parts = [(text.replace("\t", "        "), role) for text, role in line]
        c.segments(c.u(14), c.u(8) + index * line_h, parts, size)


def draw_terminal(c: Canvas, gen: TextGen) -> None:
    """Terminal window with several commands and their output."""
    top = _titlebar(
        c,
        f"dev \u2014 {gen.ident('kebab', 2)} \u2014 {c.rng.randint(80, 240)}x{c.rng.randint(24, 70)}",
    )
    if c.lh >= 500 and c.rng.random() < 0.4:
        names = [gen.pick(("zsh", "bash", "ssh", "logs", "build")) for _ in range(3)]
        with c.pane(0, top, c.w, top + c.u(34), "panel") as pane:
            _tab_strip(pane, names, c.rng.randrange(3))
        top += c.u(34)
    with c.pane(0, top, c.w, c.h) as pane:
        _terminal_pane(pane, gen, c.rng.choice((12.5, 13, 14)))


# --- browser ----------------------------------------------------------------


def _browser_chrome(c: Canvas, gen: TextGen) -> int:
    """Tab strip and address bar; returns the y where the page starts."""
    tabs_h, bar_h = c.u(38), c.u(42)
    titles = [gen.title(1, 3) for _ in range(c.rng.randint(1, 6))]
    with c.pane(0, 0, c.w, tabs_h, "panel2") as pane:
        with pane.pane(
            pane.u(76), pane.u(6), pane.w - pane.u(60), pane.h, "panel2"
        ) as strip:
            _tab_strip(strip, titles)
        for index, color in enumerate(_LIGHTS):
            pane.dot(pane.u(18 + 20 * index), pane.h / 2, 6, color)
    c.box(0, tabs_h, c.w, tabs_h + bar_h, fill="bg")
    mid = tabs_h + bar_h / 2
    for index, glyph in enumerate(("\u2190", "\u2192", "\u21bb")):
        c.text(c.u(22 + 32 * index), mid, glyph, 15, "sans", "dim", "mm")
    c.box(
        c.u(112),
        tabs_h + c.u(7),
        c.w - c.u(84),
        tabs_h + bar_h - c.u(7),
        fill="panel",
        radius=14,
    )
    host = gen.pick(("docs", "app", "console", "status", "wiki"))
    path = "/".join(gen.pick(NOUNS) for _ in range(c.rng.randint(1, 3)))
    c.text(
        c.u(130), mid, f"https://{host}.example.com/{path}", 12.5, "sans", "fg", "lm"
    )
    c.text(c.w - c.u(30), mid, "\u22ee", 16, "sans", "dim", "mm")
    c.dot(c.w - c.u(60), mid, 10, "accent")
    c.hline(tabs_h + bar_h - 1)
    return tabs_h + bar_h


def draw_browser(c: Canvas, gen: TextGen) -> None:
    """Browser window showing a docs page, dashboard, tracker or form."""
    top = _browser_chrome(c, gen)
    with c.pane(0, top, c.w, c.h) as pane:
        c.rng.choice(PAGES)(pane, gen)


# --- diff -------------------------------------------------------------------


def _hunk(gen: TextGen, lang: str, count: int) -> list[tuple[str, str]]:
    """``(sign, line)`` pairs: context, additions and removals."""
    rng = gen.rng
    out: list[tuple[str, str]] = []
    for line in gen.function(lang) + gen.function(lang):
        roll = rng.random() if line.strip() else 1.0
        indent = line[: len(line) - len(line.lstrip())]
        if roll < 0.14:
            out += [("-", line), ("+", indent + gen.statement(lang))]
        elif roll < 0.23:
            out.append(("+", line))
        elif roll < 0.29:
            out.append(("-", line))
        else:
            out.append((" ", line))
    return out[:count]


def _diff_row(
    c: Canvas,
    y: int,
    line_h: int,
    sign: str,
    numbers: tuple[int, int],
    line: str,
    lang: str,
) -> None:
    fill = {"+": "add", "-": "rem"}.get(sign)
    if fill:
        c.box(0, y, c.w, y + line_h, fill=fill)
    old, new = numbers
    if sign != "+":
        c.text(c.u(44), y + c.u(3), str(old), 12, "mono", "dim", "ra")
    if sign != "-" and c.lw >= 420:
        c.text(c.u(92), y + c.u(3), str(new), 12, "mono", "dim", "ra")
    x = c.u(108 if c.lw >= 420 else 58)
    c.text(x, y + c.u(3), sign, 12.5, "mono", {"+": "ok", "-": "err"}.get(sign, "dim"))
    c.segments(x + c.u(18), y + c.u(3), highlight(line, lang), 12.5)


def _diff_file(c: Canvas, gen: TextGen, y: int, only: str = "") -> int:
    """One file header plus hunks from ``y``; returns the y below it."""
    rng = gen.rng
    lang = gen.pick(LANGUAGES)
    line_h, head_h = c.u(21), c.u(40)
    c.box(0, y, c.w, y + head_h, fill="panel")
    x = c.text(c.u(16), y + head_h / 2, gen.path(lang), 12.5, "mono", "fg", "lm")
    x = c.text(
        x + c.u(16), y + head_h / 2, f"+{rng.randint(1, 80)}", 12, "bold", "ok", "lm"
    )
    c.text(
        x + c.u(8),
        y + head_h / 2,
        f"\u2212{rng.randint(0, 40)}",
        12,
        "bold",
        "err",
        "lm",
    )
    c.hline(y + head_h - 1)
    y += head_h
    old = new = rng.randint(1, 500)
    for _ in range(rng.randint(1, 3)):
        c.box(0, y, c.w, y + line_h, fill="sel")
        label = f"@@ -{old},{rng.randint(6, 30)} +{new},{rng.randint(6, 30)} @@ {gen.ident()}"
        c.text(c.u(16), y + c.u(3), label, 12, "mono", "dim")
        y += line_h
        for sign, line in _hunk(gen, lang, rng.randint(6, 22)):
            if only and sign not in (" ", only):
                continue
            _diff_row(c, y, line_h, sign, (old, new), line, lang)
            old += sign != "+"
            new += sign != "-"
            y += line_h
        old = new = old + rng.randint(8, 90)
    return y + c.u(18)


def _diff_column(c: Canvas, seed: int, only: str) -> None:
    """Fill pane ``c`` with file diffs replayed from ``seed``."""
    gen = TextGen(random.Random(seed))
    y = 0
    while y < c.h:
        y = _diff_file(c, gen, y, only)


def draw_diff(c: Canvas, gen: TextGen) -> None:
    """Review tool: change summary, then unified or side-by-side file diffs."""
    top = c.u(58)
    c.box(0, 0, c.w, top, fill="panel")
    title = f"{gen.title(3, 5)} #{c.rng.randint(12, 9800)}"
    x = c.text(c.u(20), c.u(10), title, 15, "bold", "fg")
    c.badge(x + c.u(14), c.u(10), gen.pick(("open", "draft", "approved")), "ok")
    branch = f"{gen.ident('kebab', 2)}  \u2190  feat/{gen.ident('kebab', 2)}"
    c.text(c.u(20), c.u(34), branch, 11.5, "mono", "dim")
    if c.lw >= 620:
        c.button(-c.u(20), c.u(12), "Review changes", primary=True)
    c.hline(top - 1)
    left = 0
    if c.lw >= 1200:
        left = c.u(280)
        with c.pane(0, top, left, c.h, "panel") as pane:
            _file_tree(pane, gen, gen.pick(LANGUAGES))
    seed = c.rng.getrandbits(48)
    if c.lw >= 1100 and c.rng.random() < 0.5:
        mid = (left + c.w) // 2
        with c.pane(left, top, mid, c.h) as pane:
            _diff_column(pane, seed, "-")
            pane.vline(pane.w - 1)
        with c.pane(mid, top, c.w, c.h) as pane:
            _diff_column(pane, seed, "+")
    else:
        with c.pane(left, top, c.w, c.h) as pane:
            _diff_column(pane, seed, "")


# --- dialog -----------------------------------------------------------------


def _dialog_details(c: Canvas, gen: TextGen, x: int, y: int, width: int) -> int:
    lines = gen.stack("py", c.rng.randint(1, 3))[-5:]
    lines.insert(0, f"code: E{c.rng.randint(1000, 9999)}  ref: {gen.hexid(12)}")
    step = c.u(18)
    bottom = y + c.u(20) + step * len(lines)
    c.box(x, y, x + width, bottom, fill="panel", outline="border", radius=6)
    with c.pane(
        x + c.u(12), y + c.u(10), x + width - c.u(12), bottom - c.u(8), "panel"
    ) as pane:
        for index, line in enumerate(lines):
            pane.text(0, index * step, line, 11.5, "mono", "dim")
    return bottom + c.u(18)


def _dialog(c: Canvas, gen: TextGen) -> None:
    """The dialog itself; ``c`` is its pane."""
    rng = c.rng
    role, glyph = rng.choice(
        (("err", "\u00d7"), ("err", "!"), ("warn", "!"), ("accent", "?"))
    )
    c.box(0, 0, c.w, c.h, outline="border", radius=0)
    head = c.u(36)
    c.box(0, 0, c.w, head, fill="panel")
    c.text(c.u(16), head / 2, gen.title(1, 2), 12.5, "bold", "fg", "lm")
    c.text(c.w - c.u(20), head / 2, "\u00d7", 15, "sans", "dim", "mm")
    c.hline(head - 1)
    pad = c.u(24)
    c.dot(pad + c.u(22), head + pad + c.u(22), 22, role)
    c.text(pad + c.u(22), head + pad + c.u(21), glyph, 26, "bold", "#ffffff", "mm")
    x = pad + c.u(62)
    width = c.w - x - pad
    title = f"{gen.pick(ERRORS)}: {gen.pick(VERBS)} {gen.pick(NOUNS)} failed"
    y = c.paragraph(x, head + pad, title, width, 16, "fg", "bold", 1.35) + c.u(6)
    y = c.paragraph(x, y, gen.sentence(14, 30), width, 13, "dim") + c.u(12)
    if c.h - y > c.u(190):
        y = _dialog_details(c, gen, x, y, width)
    labels = rng.choice(
        (("Retry", "Cancel"), ("Reload", "Dismiss"), ("Send report", "Close"))
    )
    top = c.h - c.u(54)
    edge = c.button(-pad, top, labels[0], primary=True)
    c.button(edge - c.u(12) - c.w, top, labels[1])
    c.text(pad, top + c.u(15), "\u2610  Do not show again", 12, "sans", "dim", "lm")


def draw_dialog(c: Canvas, gen: TextGen) -> None:
    """An error or confirmation dialog over a dimmed application window."""
    backdrop = c.rng.choice((draw_ide, draw_browser, draw_terminal))
    backdrop(c, gen)
    c.dim(c.rng.uniform(0.35, 0.55))
    width = min(c.w - c.u(40), c.u(c.rng.choice((460, 520, 600))))
    height = min(c.h - c.u(40), c.u(c.rng.choice((300, 360, 440))))
    left, top = (c.w - width) // 2, (c.h - height) // 2 - c.u(10)
    shadow = c.u(5)
    c.box(
        left + shadow,
        top + shadow,
        left + width + shadow,
        top + height + shadow,
        fill="#000000",
    )
    with c.pane(left, top, left + width, top + height) as pane:
        _dialog(pane, gen)


# --- chart ------------------------------------------------------------------


def draw_chart(c: Canvas, gen: TextGen) -> None:
    """A grid of chart cards under a toolbar."""
    top = c.u(52)
    c.box(0, 0, c.w, top, fill="panel")
    c.text(c.u(20), top / 2, gen.title(2, 4), 15, "bold", "fg", "lm")
    if c.lw >= 620:
        edge = c.button(-c.u(20), c.u(11), "Export", size=12)
        c.button(edge - c.u(10) - c.w, c.u(11), "Last 24 h", size=12)
    c.hline(top - 1)
    cols = 1 if c.lw < 700 else 2 if c.lw < 1500 else 3
    rows = max(1, round((c.lh - 52) / 330))
    gap = c.u(16)
    card_w = (c.w - gap * (cols + 1)) / cols
    card_h = (c.h - top - gap * (rows + 1)) / rows
    for row in range(rows):
        for col in range(cols):
            x = gap + col * (card_w + gap)
            y = top + gap + row * (card_h + gap)
            plot_panel(
                c, gen, (round(x), round(y), round(x + card_w), round(y + card_h))
            )


_SCENES: dict[str, Callable[[Canvas, TextGen], None]] = {
    "ide": draw_ide,
    "terminal": draw_terminal,
    "browser": draw_browser,
    "diff": draw_diff,
    "dialog": draw_dialog,
    "chart": draw_chart,
}
_THEMES = {
    "ide": (*DARK_THEMES, *DARK_THEMES, *LIGHT_THEMES),
    "terminal": (*DARK_THEMES, *DARK_THEMES, "sand"),
    "browser": (*LIGHT_THEMES, *LIGHT_THEMES, "dusk"),
    "diff": tuple(THEMES),
    "dialog": tuple(THEMES),
    "chart": tuple(THEMES),
}


def device_scale(width: int, rng: random.Random) -> float:
    """Device pixel ratio for a capture this wide, with a seeded zoom level."""
    base = 2.0 if width >= 2880 else 1.0
    zoom = rng.choice((1.0, 1.0, 1.1, 1.25)) if width >= 1280 else 1.0
    return base * zoom


def render(kind: str, width: int, height: int, seed: int) -> Image.Image:
    """Render one synthetic screenshot."""
    rng = random.Random(seed)
    theme = rng.choice(_THEMES[kind])
    canvas = Canvas(width, height, device_scale(width, rng), theme, rng)
    _SCENES[kind](canvas, TextGen(rng))
    return canvas.img
