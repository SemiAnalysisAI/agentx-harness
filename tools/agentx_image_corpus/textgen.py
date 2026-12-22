# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seeded generator of code-like, log-like and prose-like filler text.

Everything is assembled from the small word lists below, so no line is copied
from a real project, log or page.
"""

from __future__ import annotations

import random
import re


def _words(text: str) -> tuple[str, ...]:
    return tuple(text.split())


NOUNS = _words(
    "batch buffer cache channel chunk client cluster codec config cursor "
    "digest driver encoder entry event frame gateway handle header index job "
    "ledger layout lease limit loader manifest metric node offset packet page "
    "parser payload pipeline plan pool probe queue record region registry "
    "replica request result retry route row sample schema scope segment "
    "session shard signal slot snapshot socket span stage state stream table "
    "task tensor timer token trace tracker tree vector window worker"
)
VERBS = _words(
    "apply build check close collect commit compact decode drain emit encode "
    "fetch filter flush load map merge open pack parse plan poll probe push "
    "read reduce refresh release render reset resolve retry route scan seal "
    "send split start stop store sync trim update validate write"
)
ADJECTIVES = _words(
    "active cached cold dirty empty final idle local next open partial "
    "pending primary ready remote sealed shared stale steady warm"
)
TYPES = ("int", "str", "bool", "float", "bytes", "Path", "Result", "Config")
LEVELS = ("INFO", "INFO", "INFO", "DEBUG", "WARN", "ERROR")
ERRORS = _words(
    "TimeoutError ValueError KeyError ConnectionReset SchemaMismatch "
    "QuotaExceeded ChecksumError LeaseExpired"
)

_LANGS = {
    "py": {
        "comment": "#",
        "fn": "def {name}({args}) -> {type}:",
        "let": "{var} = {expr}",
        "if": "if {cond}:",
        "for": "for {var} in {expr}:",
        "ret": "return {expr}",
        "end": "",
        "kw": "def return if for in not is None True False import from as "
        "class with try except raise await async else elif pass",
    },
    "ts": {
        "comment": "//",
        "fn": "export function {name}({args}): {type} {{",
        "let": "const {var} = {expr};",
        "if": "if ({cond}) {{",
        "for": "for (const {var} of {expr}) {{",
        "ret": "return {expr};",
        "end": "}",
        "kw": "export function const let return if for of new await async "
        "import from class interface type null true false else",
    },
    "rs": {
        "comment": "//",
        "fn": "pub fn {name}({args}) -> {type} {{",
        "let": "let {var} = {expr};",
        "if": "if {cond} {{",
        "for": "for {var} in {expr} {{",
        "ret": "return {expr};",
        "end": "}",
        "kw": "pub fn let mut return if for in match impl struct use mod "
        "self true false else async await",
    },
    "go": {
        "comment": "//",
        "fn": "func {name}({args}) {type} {{",
        "let": "{var} := {expr}",
        "if": "if {cond} {{",
        "for": "for _, {var} := range {expr} {{",
        "ret": "return {expr}",
        "end": "}",
        "kw": "func return if for range var type struct package import nil "
        "true false else defer go",
    },
}
LANGUAGES = tuple(_LANGS)

_TOKEN_RE = re.compile(
    r"(?P<str>\"[^\"]*\"|'[^']*')|(?P<num>\b\d[\d_.]*\b)"
    r"|(?P<word>[A-Za-z_]\w*)|(?P<other>\s+|.)"
)

Segment = tuple[str, str]


def _word_role(word: str, rest: str, keywords: frozenset[str]) -> str:
    if word in keywords:
        return "kw"
    if rest.startswith("("):
        return "func"
    if word[0].isupper():
        return "type"
    return "fg"


def highlight(line: str, lang: str) -> list[Segment]:
    """Split one generated code line into ``(text, role)`` segments."""
    spec = _LANGS[lang]
    stripped = line.lstrip()
    if stripped.startswith(spec["comment"]):
        return [(line, "comment")]
    keywords = frozenset(spec["kw"].split())
    segments: list[Segment] = []
    for match in _TOKEN_RE.finditer(line):
        kind, text = match.lastgroup, match.group()
        if kind == "word":
            kind = _word_role(text, line[match.end() :], keywords)
        elif kind == "other":
            kind = "dim" if text.strip() else "fg"
        segments.append((text, kind))
    return segments


class TextGen:
    """Filler text drawn from one ``random.Random``."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def pick(self, items: tuple | list) -> str:
        return items[self.rng.randrange(len(items))]

    def ident(self, style: str = "snake", parts: int = 0) -> str:
        """A made-up identifier such as ``flush_stale_shard``."""
        count = parts or self.rng.randint(2, 3)
        words = [self.pick(VERBS)] + [
            self.pick(NOUNS if i else ADJECTIVES + NOUNS) for i in range(count - 1)
        ]
        if style == "camel":
            return words[0] + "".join(w.title() for w in words[1:])
        if style == "pascal":
            return "".join(w.title() for w in words[1:] + words[:1])
        if style == "const":
            return "_".join(words[1:]).upper()
        if style == "kebab":
            return "-".join(words)
        return "_".join(words)

    def var(self) -> str:
        return self.pick(NOUNS) + self.pick(("", "", "s", "_id", "_map", "_len"))

    def hexid(self, length: int = 7) -> str:
        return "".join(self.rng.choice("0123456789abcdef") for _ in range(length))

    def path(self, lang: str = "", depth: int = 0) -> str:
        """A made-up relative file path."""
        ext = lang or self.pick(LANGUAGES + ("md", "toml", "yaml", "json"))
        dirs = [self.pick(NOUNS) for _ in range(depth or self.rng.randint(1, 3))]
        root = self.pick(("src", "pkg", "lib", "app", "internal", "tests"))
        return "/".join([root, *dirs, f"{self.ident(parts=2)}.{ext}"])

    def sentence(self, low: int = 6, high: int = 14) -> str:
        """A grammatical-looking sentence with no meaning."""
        target = self.rng.randint(low, high)
        words: list[str] = []
        while len(words) < target:
            words += [
                self.pick(("the", "each", "a", "every", "one")),
                self.pick(ADJECTIVES),
                self.pick(NOUNS),
                self.pick(VERBS) + "s",
                self.pick(("the", "its", "that", "any")),
                self.pick(NOUNS),
                self.pick(("before", "after", "while", "when", "until", "and")),
            ]
        text = " ".join(words[:target])
        return text[0].upper() + text[1:] + "."

    def title(self, low: int = 2, high: int = 4) -> str:
        count = self.rng.randint(low, high)
        words = [self.pick(ADJECTIVES + VERBS)] + [
            self.pick(NOUNS) for _ in range(count - 1)
        ]
        return " ".join(w.title() for w in words)

    def expr(self) -> str:
        rng = self.rng
        choice = rng.randrange(6)
        if choice == 0:
            return f"{self.ident()}({self.var()}, {self.var()})"
        if choice == 1:
            return f"{self.var()}.{self.pick(VERBS)}({rng.randint(1, 512)})"
        if choice == 2:
            return f'"{self.ident("kebab", 2)}"'
        if choice == 3:
            return f"{self.var()} + {rng.randint(1, 64)}"
        if choice == 4:
            return f"{self.ident('pascal', 2)}({self.var()})"
        return f"{self.var()}[{self.var()}]"

    def cond(self) -> str:
        op = self.pick(("==", "!=", "<", ">=", ">"))
        return f"{self.var()} {op} {self.rng.randint(0, 255)}"

    def _body(self, lang: str, depth: int, budget: int) -> list[str]:
        spec, rng, pad = _LANGS[lang], self.rng, "    " * depth
        lines: list[str] = []
        while len(lines) < budget:
            roll = rng.random()
            if roll < 0.12:
                lines.append(f"{pad}{spec['comment']} {self.sentence(4, 9).lower()}")
            elif roll < 0.3 and depth < 3 and budget - len(lines) > 3:
                kind = "if" if rng.random() < 0.6 else "for"
                head = spec[kind].format(
                    cond=self.cond(), var=self.var(), expr=self.var()
                )
                inner = self._body(lang, depth + 1, rng.randint(1, 3))
                lines += [pad + head, *inner]
                if spec["end"]:
                    lines.append(pad + spec["end"])
            else:
                lines.append(pad + spec["let"].format(var=self.var(), expr=self.expr()))
        return lines

    def statement(self, lang: str) -> str:
        """One made-up assignment in ``lang``."""
        return _LANGS[lang]["let"].format(var=self.var(), expr=self.expr())

    def function(self, lang: str) -> list[str]:
        """Source lines of one made-up function in ``lang``."""
        spec, rng = _LANGS[lang], self.rng
        style = "snake" if lang in ("py", "rs") else "camel"
        if lang == "py":
            args = ", ".join(
                f"{self.var()}: {self.pick(TYPES)}" for _ in range(rng.randint(0, 3))
            )
        else:
            args = ", ".join(self.var() for _ in range(rng.randint(0, 3)))
        head = spec["fn"].format(
            name=self.ident(style), args=args, type=self.pick(TYPES)
        )
        lines = [head, *self._body(lang, 1, rng.randint(3, 9))]
        lines.append("    " + spec["ret"].format(expr=self.expr()))
        if spec["end"]:
            lines.append(spec["end"])
        return lines

    def source(self, lang: str, count: int) -> list[str]:
        """At least ``count`` source lines: imports, then functions."""
        lines = [
            f"{_LANGS[lang]['comment']} {self.sentence(5, 10).lower()}",
            "",
        ]
        while len(lines) < count:
            lines += [*self.function(lang), ""]
        return lines[:count]

    def clock(self) -> str:
        rng = self.rng
        return (
            f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:"
            f"{rng.randint(0, 59):02d}.{rng.randint(0, 999):03d}"
        )

    def log_line(self) -> str:
        rng = self.rng
        level = self.pick(LEVELS)
        detail = (
            f"{self.pick(VERBS)} {self.pick(NOUNS)}={rng.randint(1, 9999)} "
            f"{self.pick(NOUNS)}_ms={rng.randint(1, 900)}"
        )
        if level == "ERROR":
            detail = f"{self.pick(ERRORS)}: {self.sentence(4, 8).lower()}"
        return f"{self.clock()} {level:<5} {self.ident(parts=2)}: {detail}"

    def stack(self, lang: str = "py", frames: int = 5) -> list[str]:
        """A made-up stack trace."""
        lines = ["Traceback (most recent call last):"]
        for _ in range(frames):
            lines.append(
                f'  File "{self.path(lang)}", line {self.rng.randint(8, 940)}, '
                f"in {self.ident()}"
            )
            lines.append(f"    {self.expr()}")
        lines.append(f"{self.pick(ERRORS)}: {self.sentence(4, 9).lower()}")
        return lines
