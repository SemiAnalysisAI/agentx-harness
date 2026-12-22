#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline backtest of the per-request output-length timing checks.

Applies the two delivered-side timing checks of the output-length check to
existing ``profile_export.jsonl`` files, which predate the in-harness check:

- content tail = end-of-response latency - ``request_latency`` (last content
  chunk). End of response is ``full_response_request_latency`` when exported,
  otherwise ``http_req_duration``. Flagged when > ratio x end latency AND
  > the absolute floor.
- first-content gap = ``time_to_first_token`` - time to first response byte.
  Time to first byte is ``http_req_waiting`` plus the connection phases that
  precede it (blocked, dns, connecting, sending) when exported. Flagged when
  > the gap limit, scored only when the first byte arrived within the
  first-byte limit.

Profiling records only; warmup, errored and cancelled records are skipped.
Inputs may be ``profile_export.jsonl`` files, directories containing one, or
artifact ``.zip`` files (read in place, never extracted).

Example::

    python tools/output_length_backtest.py label=path/to/profile_export.jsonl ...
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

_PRE_FIRST_BYTE_PHASES = (
    "http_req_blocked",
    "http_req_dns_lookup",
    "http_req_connecting",
    "http_req_sending",
)


@dataclass
class PointResult:
    label: str
    source: str
    records: int = 0
    tail_checked: int = 0
    tail_flagged: int = 0
    gap_checked: int = 0
    gap_flagged: int = 0
    raw_gap_flagged: int = 0
    tails_ms: list[float] = field(default_factory=list)
    gaps_ms: list[float] = field(default_factory=list)
    end_source: set[str] = field(default_factory=set)


def _value(record: dict, tag: str) -> float | None:
    metric = record.get("metrics", {}).get(tag)
    if not isinstance(metric, dict):
        return None
    value = metric.get("value")
    return float(value) if isinstance(value, (int, float)) else None


def _iter_jsonl_streams(path: Path) -> Iterator[tuple[str, io.TextIOBase]]:
    if path.is_dir():
        for candidate in sorted(path.rglob("profile_export.jsonl")):
            with candidate.open(encoding="utf-8") as handle:
                yield str(candidate), handle
        return
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith("profile_export.jsonl"):
                    with archive.open(name) as raw:
                        yield f"{path}:{name}", io.TextIOWrapper(raw, "utf-8")
        return
    with path.open(encoding="utf-8") as handle:
        yield str(path), handle


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def scan(
    label: str,
    source: str,
    lines: Iterable[str],
    *,
    tail_ratio: float,
    tail_min_ms: float,
    gap_ms: float,
    first_byte_max_ms: float,
) -> PointResult:
    result = PointResult(label=label, source=source)
    for line in lines:
        if not line.strip():
            continue
        record = json.loads(line)
        metadata = record.get("metadata", {})
        if (
            metadata.get("benchmark_phase") != "profiling"
            or metadata.get("was_cancelled")
            or record.get("error")
        ):
            continue
        result.records += 1

        last_content = _value(record, "request_latency")
        end = _value(record, "full_response_request_latency")
        end_tag = "full_response_request_latency"
        if end is None:
            # http_req_duration covers sending + waiting + receiving; add the
            # connection phases before it so both ends are measured from start.
            end = _value(record, "http_req_duration")
            end_tag = "http_req_duration"
            if end is not None:
                end += sum(
                    v
                    for tag in _PRE_FIRST_BYTE_PHASES
                    if tag != "http_req_sending" and (v := _value(record, tag))
                )
        if last_content is not None and end is not None and end > 0:
            result.end_source.add(end_tag)
            tail = end - last_content
            result.tail_checked += 1
            result.tails_ms.append(tail)
            if tail > tail_min_ms and tail > tail_ratio * end:
                result.tail_flagged += 1

        ttft = _value(record, "time_to_first_token")
        waiting = _value(record, "http_req_waiting")
        if ttft is None or waiting is None:
            continue
        first_byte = waiting + sum(
            v for tag in _PRE_FIRST_BYTE_PHASES if (v := _value(record, tag))
        )
        if first_byte > first_byte_max_ms:
            continue
        gap = ttft - first_byte
        result.gap_checked += 1
        result.gaps_ms.append(gap)
        if gap > gap_ms:
            result.gap_flagged += 1
        if ttft - waiting > gap_ms:
            result.raw_gap_flagged += 1
    return result


def _share(n: int, d: int) -> str:
    return f"{n / d:.3f}" if d else "n/a"


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def verdict(
    result: PointResult, max_failure_ratio: float, max_late_ratio: float
) -> str:
    if not result.records:
        return "no_data"
    fail = []
    if (
        result.tail_checked
        and result.tail_flagged / result.tail_checked > max_failure_ratio
    ):
        fail.append("tail")
    if result.gap_checked and result.gap_flagged / result.gap_checked > max_late_ratio:
        fail.append("first_content")
    return "FAIL (" + "+".join(fail) + ")" if fail else "PASS"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "inputs",
        nargs="+",
        help="label=path or path; path is a profile_export.jsonl, a directory, or a zip",
    )
    parser.add_argument("--tail-ratio", type=float, default=0.05)
    parser.add_argument("--tail-min-ms", type=float, default=100.0)
    parser.add_argument("--gap-ms", type=float, default=2.0)
    parser.add_argument("--first-byte-max-ms", type=float, default=10_000.0)
    parser.add_argument("--max-failure-ratio", type=float, default=0.005)
    parser.add_argument("--max-late-first-content-ratio", type=float, default=0.02)
    parser.add_argument("--json", action="store_true", help="emit JSON lines")
    args = parser.parse_args(argv)

    results: list[PointResult] = []
    for spec in args.inputs:
        label, _, raw_path = spec.rpartition("=")
        path = Path(raw_path)
        first = len(results)
        for source, stream in _iter_jsonl_streams(path):
            point_label = label or Path(source.split(":")[-1]).parent.name or source
            results.append(
                scan(
                    point_label,
                    source,
                    stream,
                    tail_ratio=args.tail_ratio,
                    tail_min_ms=args.tail_min_ms,
                    gap_ms=args.gap_ms,
                    first_byte_max_ms=args.first_byte_max_ms,
                )
            )
        if label and len(results) - first > 1:
            # One label over several exports: keep the points distinguishable.
            for r in results[first:]:
                parent = Path(r.source.split(":")[-1]).parent
                r.label = f"{label}/{parent.parent.name}/{parent.name}"

    if args.json:
        for r in results:
            print(
                json.dumps(
                    {
                        "label": r.label,
                        "source": r.source,
                        "records": r.records,
                        "tail_checked": r.tail_checked,
                        "tail_flagged": r.tail_flagged,
                        "gap_checked": r.gap_checked,
                        "gap_flagged": r.gap_flagged,
                        "raw_gap_flagged": r.raw_gap_flagged,
                        "tail_p50_ms": _percentile(r.tails_ms, 0.5),
                        "tail_p90_ms": _percentile(r.tails_ms, 0.9),
                        "gap_p50_ms": _percentile(r.gaps_ms, 0.5),
                        "gap_p90_ms": _percentile(r.gaps_ms, 0.9),
                        "end_source": sorted(r.end_source),
                        "verdict": verdict(
                            r, args.max_failure_ratio, args.max_late_first_content_ratio
                        ),
                    }
                )
            )
        return 0

    print(
        "| point | records | tail flagged | tail p50 / p90 ms | first-content gap > "
        f"{args.gap_ms:g} ms | gap p50 / p90 ms | verdict |"
    )
    print("|---|---|---|---|---|---|---|")
    for r in results:
        print(
            f"| {r.label} | {r.records} | {r.tail_flagged} ({_share(r.tail_flagged, r.tail_checked)}) "
            f"| {_ms(_percentile(r.tails_ms, 0.5))} / {_ms(_percentile(r.tails_ms, 0.9))} "
            f"| {r.gap_flagged} ({_share(r.gap_flagged, r.gap_checked)}) "
            f"| {_ms(_percentile(r.gaps_ms, 0.5))} / {_ms(_percentile(r.gaps_ms, 0.9))} "
            f"| {verdict(r, args.max_failure_ratio, args.max_late_first_content_ratio)} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
