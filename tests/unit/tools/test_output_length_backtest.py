# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the offline output-length timing backtest."""

import json
import zipfile

from tools.output_length_backtest import main, scan, verdict


def _line(
    *,
    latency: float = 1000.0,
    full: float | None = 1001.0,
    http: float | None = None,
    ttft: float = 100.5,
    waiting: float = 100.0,
    phase: str = "profiling",
    error: dict | None = None,
) -> str:
    metrics = {
        "request_latency": {"value": latency, "unit": "ms"},
        "time_to_first_token": {"value": ttft, "unit": "ms"},
        "http_req_waiting": {"value": waiting, "unit": "ms"},
    }
    if full is not None:
        metrics["full_response_request_latency"] = {"value": full, "unit": "ms"}
    if http is not None:
        metrics["http_req_duration"] = {"value": http, "unit": "ms"}
    return json.dumps(
        {
            "metadata": {"benchmark_phase": phase, "was_cancelled": False},
            "metrics": metrics,
            "error": error,
        }
    )


_KW = dict(tail_ratio=0.05, tail_min_ms=100.0, gap_ms=2.0, first_byte_max_ms=10_000.0)


def test_healthy_records_pass() -> None:
    result = scan("p", "s", [_line() for _ in range(100)], **_KW)
    assert (result.records, result.tail_flagged, result.gap_flagged) == (100, 0, 0)
    assert verdict(result, 0.005, 0.02) == "PASS"


def test_content_stop_is_flagged_from_http_duration_fallback() -> None:
    lines = [_line(full=None, http=1000.0) for _ in range(98)]
    lines += [_line(latency=600.0, full=None, http=1000.0) for _ in range(2)]
    result = scan("p", "s", lines, **_KW)
    assert result.tail_flagged == 2
    assert result.end_source == {"http_req_duration"}
    assert verdict(result, 0.005, 0.02) == "FAIL (tail)"


def test_late_first_content_is_flagged() -> None:
    lines = [_line(ttft=108.0) for _ in range(5)] + [_line() for _ in range(95)]
    result = scan("p", "s", lines, **_KW)
    assert result.gap_flagged == 5
    assert verdict(result, 0.005, 0.02) == "FAIL (first_content)"


def test_slow_first_byte_is_not_scored_and_exclusions_apply() -> None:
    lines = [
        _line(ttft=12_010.0, waiting=12_000.0),
        _line(phase="warmup", latency=1.0),
        _line(error={"type": "E"}, latency=1.0),
    ]
    result = scan("p", "s", lines, **_KW)
    assert result.records == 1
    assert result.gap_checked == 0


def test_main_reads_zip_in_place(tmp_path, capsys) -> None:
    archive = tmp_path / "artifact.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(
            "agentic/aiperf_artifacts/profile_export.jsonl",
            "\n".join(_line(latency=500.0) for _ in range(10)) + "\n",
        )
    assert main([f"point={archive}", "--json"]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["label"] == "point"
    assert row["tail_flagged"] == 10
    assert row["verdict"] == "FAIL (tail)"
