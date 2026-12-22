# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the per-request output-length check (generated vs delivered vs cap)."""

from __future__ import annotations

import pytest
from pytest import param

from aiperf.common.enums import CreditPhase
from aiperf.common.models import (
    ErrorDetails,
    ParsedResponse,
    ParsedResponseRecord,
    RequestRecord,
)
from aiperf.common.models.output_length_models import (
    OutputLengthRecordCheck,
    OutputLengthStatus,
    is_truthy_extra_input,
)
from aiperf.common.models.record_models import TextResponseData
from aiperf.common.models.trace_models import AioHttpTraceData
from aiperf.metrics.output_length_check import (
    OutputLengthTally,
    OutputLengthThresholds,
    evaluate_output_length,
)
from tests.unit.metrics.conftest import _create_test_request_info

MS = 1_000_000
START = 1_000 * MS


def make_record(
    *,
    cap: int | None = 100,
    generated: int | None = 100,
    content_ms: list[float] | None = None,
    chunk_usage: list[int] | None = None,
    first_byte_ms: float | None = 100.0,
    end_ms: float | None = None,
    sent_ignore_eos: bool | None = True,
    finish_reason: str | None = "length",
    error: ErrorDetails | None = None,
    cancelled: bool = False,
) -> ParsedResponseRecord:
    """Build a streaming record.

    ``content_ms`` are content-chunk arrival times relative to request start.
    The first response byte is a role-only chunk at ``first_byte_ms`` (when it
    precedes the first content chunk). The final usage-only chunk lands 1 ms
    after the last content chunk unless ``end_ms`` moves the HTTP end later.
    """
    if content_ms is None:
        content_ms = [100.0 + 10.0 * i for i in range(10)]
    info = _create_test_request_info()
    info.sent_max_tokens = cap
    info.sent_max_tokens_field = "max_completion_tokens" if cap is not None else None
    info.sent_ignore_eos = sent_ignore_eos

    responses: list[ParsedResponse] = []
    if first_byte_ms is not None and (not content_ms or first_byte_ms < content_ms[0]):
        responses.append(ParsedResponse(perf_ns=START + int(first_byte_ms * MS)))
    for i, t in enumerate(content_ms):
        usage = {"completion_tokens": chunk_usage[i]} if chunk_usage else None
        responses.append(
            ParsedResponse(
                perf_ns=START + int(t * MS),
                data=TextResponseData(text="x"),
                usage=usage,
            )
        )
    last_ms = content_ms[-1] if content_ms else (first_byte_ms or 1.0)
    final_ms = last_ms + 1.0 if end_ms is None else end_ms - 0.5
    if generated is not None:
        responses.append(
            ParsedResponse(
                perf_ns=START + int(final_ms * MS),
                usage={"completion_tokens": generated, "prompt_tokens": 10},
            )
        )
    http_end_ms = final_ms + 0.5 if end_ms is None else end_ms

    trace = None
    if first_byte_ms is not None:
        trace = AioHttpTraceData(
            request_send_start_perf_ns=START,
            request_send_end_perf_ns=START + MS // 10,
            response_receive_start_perf_ns=START + int(first_byte_ms * MS),
        )
    request = RequestRecord(
        request_info=info,
        model_name="test-model",
        start_perf_ns=START,
        timestamp_ns=START,
        end_perf_ns=START + int(http_end_ms * MS),
        error=error,
        trace_data=trace,
        cancellation_perf_ns=START + 5 * MS if cancelled else None,
    )
    return ParsedResponseRecord(
        request=request, responses=responses, finish_reason=finish_reason
    )


def check(record: ParsedResponseRecord, **kwargs) -> OutputLengthRecordCheck:
    kwargs.setdefault("phase", CreditPhase.PROFILING)
    kwargs.setdefault("streaming", True)
    return evaluate_output_length(record, **kwargs)


class TestEvaluateOutputLength:
    def test_healthy_stream_passes(self) -> None:
        result = check(make_record())
        assert result.output_length_status == OutputLengthStatus.OK
        assert result.requested_osl == 100
        assert result.requested_osl_field == "max_completion_tokens"
        assert result.generated_output_tokens == 100
        assert result.osl_shortfall_tokens == 0
        assert result.finish_reason == "length"
        assert result.delivered_output_tokens is None
        assert result.content_tail_ms == pytest.approx(1.5)
        assert result.first_content_gap_ms == pytest.approx(0.0)
        assert result.first_content_gap_scored is True

    def test_exact_cap_with_per_chunk_usage(self) -> None:
        result = check(
            make_record(
                cap=10,
                generated=10,
                chunk_usage=list(range(1, 11)),
            )
        )
        assert result.output_length_status == OutputLengthStatus.OK
        assert result.delivered_output_tokens == 10

    def test_cap_of_one(self) -> None:
        result = check(
            make_record(cap=1, generated=1, content_ms=[100.0], chunk_usage=[1])
        )
        assert result.output_length_status == OutputLengthStatus.OK
        assert result.delivered_output_tokens == 1
        assert result.osl_shortfall_tokens == 0

    def test_content_stops_early_while_usage_reports_cap_fails(self) -> None:
        """Parser withholds text: 20 content chunks arrive, then 800 ms of
        silence until usage reports the full cap."""
        content = [100.0 + 10.0 * i for i in range(20)]
        result = check(
            make_record(cap=100, generated=100, content_ms=content, end_ms=1100.0)
        )
        assert result.output_length_status == OutputLengthStatus.CONTENT_STOP
        assert result.generated_output_tokens == 100
        assert result.osl_shortfall_tokens == 0
        assert result.content_tail_flagged is True
        assert result.content_tail_ms == pytest.approx(810.0)

    def test_content_stop_detected_from_per_chunk_usage(self) -> None:
        """With continuous usage stats the delivered count is exact even when
        the tail is too short for the timing rule."""
        content = [100.0 + 1.0 * i for i in range(40)]
        result = check(
            make_record(
                cap=100,
                generated=100,
                content_ms=content,
                chunk_usage=list(range(1, 41)),
            )
        )
        assert result.output_length_status == OutputLengthStatus.CONTENT_STOP
        assert result.delivered_output_tokens == 40
        assert result.delivered_tokens_flagged is True
        assert result.content_tail_flagged is False

    def test_two_trailing_tokens_after_last_content_allowed(self) -> None:
        result = check(
            make_record(cap=100, generated=100, chunk_usage=[*range(90, 99)] + [98])
        )
        assert result.delivered_output_tokens == 98
        assert result.output_length_status == OutputLengthStatus.OK

    def test_three_trailing_tokens_fail(self) -> None:
        result = check(
            make_record(cap=100, generated=100, chunk_usage=[*range(88, 97)] + [97])
        )
        assert result.output_length_status == OutputLengthStatus.CONTENT_STOP

    def test_first_content_one_flush_after_first_byte_fails(self) -> None:
        """First byte (role chunk) at 100 ms, first content one 10 ms flush later."""
        content = [110.0 + 10.0 * i for i in range(10)]
        result = check(make_record(content_ms=content, first_byte_ms=100.0))
        assert result.output_length_status == OutputLengthStatus.LATE_FIRST_CONTENT
        assert result.first_content_gap_ms == pytest.approx(10.0)
        assert result.late_first_content_flagged is True

    def test_spec_decode_multi_token_first_chunk_without_gap_passes(self) -> None:
        """A first chunk carrying 3 accepted tokens at the first byte is fine."""
        content = [100.0 + 10.0 * i for i in range(4)]
        result = check(
            make_record(
                cap=12,
                generated=12,
                content_ms=content,
                chunk_usage=[3, 6, 9, 12],
                first_byte_ms=100.0,
            )
        )
        assert result.output_length_status == OutputLengthStatus.OK
        assert result.first_content_gap_ms == pytest.approx(0.0)
        assert result.delivered_output_tokens == 12

    def test_gap_not_scored_when_first_byte_is_slow(self) -> None:
        content = [12_010.0 + 10.0 * i for i in range(10)]
        result = check(make_record(content_ms=content, first_byte_ms=12_000.0))
        assert result.first_content_gap_ms == pytest.approx(10.0)
        assert result.first_content_gap_scored is False
        assert result.output_length_status == OutputLengthStatus.OK

    def test_short_under_ignore_eos(self) -> None:
        result = check(make_record(cap=100, generated=90, finish_reason="stop"))
        assert result.output_length_status == OutputLengthStatus.SHORT
        assert result.osl_shortfall_tokens == 10

    def test_short_without_ignore_eos_is_not_flagged(self) -> None:
        result = check(make_record(cap=100, generated=90, sent_ignore_eos=False))
        assert result.output_length_status == OutputLengthStatus.OK

    def test_ignore_eos_falls_back_to_endpoint_extra(self) -> None:
        record = make_record(cap=100, generated=90, sent_ignore_eos=None)
        assert check(record).output_length_status == OutputLengthStatus.OK
        assert (
            check(record, ignore_eos_default=True).output_length_status
            == OutputLengthStatus.SHORT
        )

    def test_long(self) -> None:
        result = check(make_record(cap=100, generated=101))
        assert result.output_length_status == OutputLengthStatus.LONG
        assert result.osl_shortfall_tokens == -1

    def test_generated_tolerance_is_configurable(self) -> None:
        record = make_record(cap=100, generated=97)
        assert check(record).output_length_status == OutputLengthStatus.SHORT
        relaxed = OutputLengthThresholds(generated_tolerance_tokens=5)
        assert (
            check(record, thresholds=relaxed).output_length_status
            == OutputLengthStatus.OK
        )

    def test_generated_failure_takes_precedence_over_content_stop(self) -> None:
        content = [100.0 + 10.0 * i for i in range(5)]
        result = check(
            make_record(cap=100, generated=50, content_ms=content, end_ms=2000.0)
        )
        assert result.output_length_status == OutputLengthStatus.SHORT
        assert result.content_tail_flagged is True

    def test_missing_usage_is_unverified(self) -> None:
        result = check(make_record(generated=None))
        assert result.output_length_status == OutputLengthStatus.UNVERIFIED
        assert result.status_reason == "no_usage"
        assert result.generated_output_tokens is None

    def test_missing_cap_is_unverified(self) -> None:
        result = check(make_record(cap=None))
        assert result.output_length_status == OutputLengthStatus.UNVERIFIED
        assert result.status_reason == "no_requested_osl"

    def test_turn_max_tokens_used_when_send_time_cap_missing(self) -> None:
        record = make_record(cap=None)
        record.request.request_info.max_tokens = 100
        result = check(record)
        assert result.requested_osl == 100
        assert result.requested_osl_field == "turn"
        assert result.output_length_status == OutputLengthStatus.OK

    def test_missing_first_byte_is_unverified(self) -> None:
        result = check(make_record(first_byte_ms=None))
        assert result.output_length_status == OutputLengthStatus.UNVERIFIED
        assert result.status_reason == "no_first_byte"

    @pytest.mark.parametrize(
        "kwargs, phase, reason",
        [
            param({"cancelled": True}, CreditPhase.PROFILING, "cancelled", id="cancelled"),
            param(
                {"error": ErrorDetails(type="ServerError", message="500")},
                CreditPhase.PROFILING,
                "error",
                id="error",
            ),
            param(
                {"error": ErrorDetails(type="TimeoutError", message="read timed out")},
                CreditPhase.PROFILING,
                "timeout",
                id="timeout",
            ),
            param({}, CreditPhase.WARMUP, "warmup", id="warmup"),
        ],
    )  # fmt: skip
    def test_exclusions(self, kwargs, phase, reason) -> None:
        result = check(make_record(**kwargs), phase=phase)
        assert result.output_length_status == OutputLengthStatus.EXCLUDED
        assert result.status_reason == reason

    def test_cancelled_metadata_flag_excludes(self) -> None:
        result = check(make_record(), was_cancelled=True)
        assert result.output_length_status == OutputLengthStatus.EXCLUDED

    def test_record_without_content_is_excluded(self) -> None:
        result = check(make_record(content_ms=[]))
        assert result.output_length_status == OutputLengthStatus.EXCLUDED

    def test_non_streaming_runs_generated_check_only(self) -> None:
        content = [100.0]
        record = make_record(content_ms=content, end_ms=5000.0)
        result = check(record, streaming=False)
        assert result.output_length_status == OutputLengthStatus.OK
        assert result.content_tail_ms is None
        assert result.first_content_gap_ms is None
        assert (
            check(make_record(generated=90), streaming=False).output_length_status
            == OutputLengthStatus.SHORT
        )


@pytest.mark.parametrize(
    "value, expected",
    [
        (True, True), (False, False), ("true", True), ("True", True), ("1", True),
        ("false", False), ("0", False), (1, True), (0, False), (None, False),
    ],
)  # fmt: skip
def test_is_truthy_extra_input(value, expected) -> None:
    assert is_truthy_extra_input(value) is expected


def _tally(**counts: int) -> OutputLengthTally:
    tally = OutputLengthTally()
    for status, n in counts.items():
        for _ in range(n):
            tally.add(
                OutputLengthRecordCheck(
                    output_length_status=OutputLengthStatus(status),
                    content_tail_flagged=status == "content_stop",
                    late_first_content_flagged=status == "late_first_content",
                    content_tail_ms=1.0,
                    status_reason="cancelled" if status == "excluded" else None,
                )
            )
    return tally


def _summarize(
    tally: OutputLengthTally, *, gated: bool = True, warn_only: bool = False
):
    return tally.summarize(
        thresholds=OutputLengthThresholds(),
        max_failure_ratio=0.005 if gated else None,
        max_late_first_content_ratio=0.02 if gated else None,
        warn_only=warn_only,
    )


class TestOutputLengthTally:
    def test_all_ok_passes(self) -> None:
        summary = _summarize(_tally(ok=1000, excluded=5))
        assert summary.verdict == "pass"
        assert summary.total_records == 1005
        assert summary.checked_records == 1000
        assert summary.status_counts["ok"] == 1000
        assert summary.excluded_reasons == {"cancelled": 5}
        assert summary.signal == "content_tail"
        assert summary.thresholds.max_failure_ratio == 0.005

    def test_failure_share_at_limit_passes(self) -> None:
        summary = _summarize(_tally(ok=995, content_stop=5))
        assert summary.failure_share == pytest.approx(0.005)
        assert summary.verdict == "pass"

    def test_failure_share_over_limit_fails(self) -> None:
        summary = _summarize(_tally(ok=994, content_stop=4, short=1, long=1))
        assert summary.failed_records == 6
        assert summary.verdict == "fail"
        assert "content_stop=4" in summary.failure_reasons[0]

    def test_late_first_content_over_limit_fails(self) -> None:
        summary = _summarize(_tally(ok=97, late_first_content=3))
        assert summary.failed_records == 0
        assert summary.late_first_content_share == pytest.approx(0.03)
        assert summary.verdict == "fail"

    def test_late_first_content_at_limit_passes(self) -> None:
        assert _summarize(_tally(ok=98, late_first_content=2)).verdict == "pass"

    def test_unverified_reported_but_not_failed(self) -> None:
        summary = _summarize(_tally(ok=90, unverified=10))
        assert summary.verdict == "pass"
        assert summary.unverified_share == pytest.approx(0.1)

    def test_all_unverified_is_no_data(self) -> None:
        assert _summarize(_tally(unverified=10)).verdict == "no_data"

    def test_nothing_checked_is_no_data(self) -> None:
        assert _summarize(_tally(excluded=3)).verdict == "no_data"

    def test_warn_only_downgrades_failure(self) -> None:
        summary = _summarize(_tally(ok=90, content_stop=10), warn_only=True)
        assert summary.verdict == "warn"
        assert summary.warn_only is True
        assert summary.gated is True

    def test_ungated_run_warns(self) -> None:
        summary = _summarize(_tally(ok=90, content_stop=10), gated=False)
        assert summary.verdict == "warn"
        assert summary.gated is False

    def test_signal_reports_per_chunk_usage(self) -> None:
        tally = OutputLengthTally()
        for _ in range(3):
            tally.add(
                OutputLengthRecordCheck(
                    output_length_status=OutputLengthStatus.OK,
                    delivered_output_tokens=10,
                    content_tail_ms=1.0,
                )
            )
        assert _summarize(tally).signal == "per_chunk_usage+content_tail"
        tally.add(
            OutputLengthRecordCheck(
                output_length_status=OutputLengthStatus.OK, content_tail_ms=1.0
            )
        )
        assert _summarize(tally).signal == "mixed"
