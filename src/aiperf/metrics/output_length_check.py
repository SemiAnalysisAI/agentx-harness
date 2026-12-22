# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-request output-length check: generated vs delivered vs sent cap.

``usage.completion_tokens`` only says what the engine generated. When a
reasoning or tool-call parser in the server frontend withholds text, the engine
can still decode to the cap under ``ignore_eos`` and report usage equal to the
cap, while the client stops receiving content early (the stream sits idle until
the usage chunk and ``[DONE]``) or receives its first content one flush after the
first response byte. Both shift latency metrics without changing usage.

Per profiling record this module checks:

1. generated: ``usage.completion_tokens`` against the cap that was actually sent
   (short only under ignore_eos; long always).
2. delivered, exact: with per-chunk usage, the cumulative completion tokens on
   the last content chunk against the generated count.
3. delivered, timing: the content tail (HTTP response end minus the last content
   chunk) against ratio and absolute limits.
4. first content: the gap between the first response byte and the first content
   chunk, scored only when the first byte arrived promptly.

Everything here is pure: the record processor evaluates each record, the
records manager tallies the results and applies the scenario gate.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from aiperf.common.enums import CreditPhase
from aiperf.common.environment import Environment
from aiperf.common.models.output_length_models import (
    OUTPUT_LENGTH_FAILURE_STATUSES,
    OutputLengthCheckSummary,
    OutputLengthRecordCheck,
    OutputLengthStatus,
    OutputLengthThresholdsInfo,
)
from aiperf.common.models.record_models import ParsedResponseRecord
from aiperf.common.models.usage_models import Usage

NANOS_PER_MS = 1_000_000

DEFAULT_WARN_FAILURE_RATIO = 0.005
"""Failure share above which an ungated run logs a warning."""

DEFAULT_WARN_LATE_FIRST_CONTENT_RATIO = 0.02
"""Late-first-content share above which an ungated run logs a warning."""

OUTPUT_LENGTH_CHECK_FAILED_REASON = "output_length_check_failed"
"""Runtime submission invalid reason tag for a failed gated check."""

OUTPUT_LENGTH_CHECK_ERROR = "OutputLengthCheckError"
"""ErrorDetails.type of the fatal error raised by a failed gated check."""


@dataclass(frozen=True, slots=True)
class OutputLengthThresholds:
    """Per-record thresholds. Defaults come from ``AIPERF_METRICS_OUTPUT_LENGTH_*``."""

    generated_tolerance_tokens: int = 0
    delivered_trailing_tokens: int = 2
    content_tail_ratio: float = 0.05
    content_tail_min_ms: float = 100.0
    first_content_gap_ms: float = 2.0
    first_byte_max_ms: float = 10_000.0

    @classmethod
    def from_environment(cls) -> OutputLengthThresholds:
        metrics = Environment.METRICS
        return cls(
            generated_tolerance_tokens=metrics.OUTPUT_LENGTH_GENERATED_TOLERANCE_TOKENS,
            delivered_trailing_tokens=metrics.OUTPUT_LENGTH_DELIVERED_TRAILING_TOKENS,
            content_tail_ratio=metrics.OUTPUT_LENGTH_CONTENT_TAIL_RATIO,
            content_tail_min_ms=metrics.OUTPUT_LENGTH_CONTENT_TAIL_MIN_MS,
            first_content_gap_ms=metrics.OUTPUT_LENGTH_FIRST_CONTENT_GAP_MS,
            first_byte_max_ms=metrics.OUTPUT_LENGTH_FIRST_BYTE_MAX_MS,
        )


def _completion_tokens(usage: Any) -> int | None:
    if not usage:
        return None
    if not isinstance(usage, Usage):
        usage = Usage(usage)
    value = usage.completion_tokens
    return int(value) if isinstance(value, (int, float)) else None


def _exclusion_reason(
    record: ParsedResponseRecord, phase: CreditPhase, was_cancelled: bool
) -> str | None:
    if phase != CreditPhase.PROFILING:
        return str(phase)
    if was_cancelled or record.request.was_cancelled:
        return "cancelled"
    error = record.request.error
    if error is not None:
        text = f"{error.type or ''} {error.message or ''}".lower()
        return "timeout" if "timeout" in text or "timed out" in text else "error"
    if not record.valid:
        return "error"
    return None


def _requested_osl(info: Any) -> tuple[int | None, str | None]:
    """Golden OSL: the cap captured on the wire, else the dataset turn cap."""
    requested = getattr(info, "sent_max_tokens", None)
    if requested is not None:
        return requested, getattr(info, "sent_max_tokens_field", None)
    turn_cap = getattr(info, "max_tokens", None)
    return (turn_cap, "turn") if turn_cap is not None else (None, None)


def _apply_delivered_signals(
    check: OutputLengthRecordCheck,
    record: ParsedResponseRecord,
    t: OutputLengthThresholds,
) -> None:
    """Fill the delivered-side fields from the content chunks of a stream."""
    content = record.content_responses
    start_ns = record.start_perf_ns
    end_ns = record.request.end_perf_ns
    last = content[-1]
    generated = check.generated_output_tokens

    delivered = _completion_tokens(last.usage)
    check.delivered_output_tokens = delivered
    if delivered is not None and generated is not None:
        check.delivered_tokens_flagged = (
            generated - delivered > t.delivered_trailing_tokens
        )

    if end_ns is not None and end_ns >= last.perf_ns:
        tail_ns = end_ns - last.perf_ns
        full_ns = end_ns - start_ns
        check.content_tail_ms = tail_ns / NANOS_PER_MS
        check.content_tail_flagged = (
            check.content_tail_ms > t.content_tail_min_ms
            and full_ns > 0
            and tail_ns > t.content_tail_ratio * full_ns
        )

    first_byte_ns = getattr(
        record.request.trace_data, "response_receive_start_perf_ns", None
    )
    if first_byte_ns is None:
        return
    check.first_content_gap_ms = (content[0].perf_ns - first_byte_ns) / NANOS_PER_MS
    check.first_content_gap_scored = (
        first_byte_ns - start_ns
    ) / NANOS_PER_MS <= t.first_byte_max_ms
    check.late_first_content_flagged = (
        check.first_content_gap_scored
        and check.first_content_gap_ms > t.first_content_gap_ms
    )


def _classify(
    check: OutputLengthRecordCheck, *, streaming: bool, t: OutputLengthThresholds
) -> tuple[OutputLengthStatus, str | None]:
    """Status precedence: missing cap/usage, generated, delivered, missing
    timestamps, first content, ok. Per-signal flags stay independent of status.
    """
    shortfall = check.osl_shortfall_tokens
    if check.requested_osl is None:
        return OutputLengthStatus.UNVERIFIED, "no_requested_osl"
    if check.generated_output_tokens is None or shortfall is None:
        return OutputLengthStatus.UNVERIFIED, "no_usage"
    if check.ignore_eos and shortfall > t.generated_tolerance_tokens:
        return OutputLengthStatus.SHORT, None
    if -shortfall > t.generated_tolerance_tokens:
        return OutputLengthStatus.LONG, None
    if not streaming:
        return OutputLengthStatus.OK, None
    if check.delivered_tokens_flagged or check.content_tail_flagged:
        return OutputLengthStatus.CONTENT_STOP, None
    if check.content_tail_ms is None and check.delivered_output_tokens is None:
        return OutputLengthStatus.UNVERIFIED, "no_request_end"
    if check.first_content_gap_ms is None:
        return OutputLengthStatus.UNVERIFIED, "no_first_byte"
    if check.late_first_content_flagged:
        return OutputLengthStatus.LATE_FIRST_CONTENT, None
    return OutputLengthStatus.OK, None


def evaluate_output_length(
    record: ParsedResponseRecord,
    *,
    phase: CreditPhase,
    was_cancelled: bool = False,
    streaming: bool,
    ignore_eos_default: bool = False,
    thresholds: OutputLengthThresholds | None = None,
) -> OutputLengthRecordCheck:
    """Evaluate one record. Never raises for missing data; returns 'unverified'."""
    t = thresholds or OutputLengthThresholds()
    info = record.request.request_info
    requested, requested_field = _requested_osl(info)
    sent_ignore_eos = getattr(info, "sent_ignore_eos", None)
    ignore_eos = sent_ignore_eos if sent_ignore_eos is not None else ignore_eos_default

    check = OutputLengthRecordCheck(
        requested_osl=requested,
        requested_osl_field=requested_field,
        ignore_eos=ignore_eos,
        finish_reason=record.finish_reason,
        output_length_status=OutputLengthStatus.OK,
    )

    excluded = _exclusion_reason(record, phase, was_cancelled)
    if excluded is not None:
        check.output_length_status = OutputLengthStatus.EXCLUDED
        check.status_reason = excluded
        return check

    generated = _completion_tokens(record.final_usage)
    check.generated_output_tokens = generated
    if requested is not None and generated is not None:
        check.osl_shortfall_tokens = requested - generated

    if streaming and record.content_responses:
        _apply_delivered_signals(check, record, t)

    check.output_length_status, check.status_reason = _classify(
        check, streaming=streaming, t=t
    )
    return check


@dataclass(slots=True)
class OutputLengthTally:
    """Run-level accumulator of per-record checks (profiling records only)."""

    total: int = 0
    status_counts: Counter = field(default_factory=Counter)
    excluded_reasons: Counter = field(default_factory=Counter)
    unverified_reasons: Counter = field(default_factory=Counter)
    content_tail_flagged: int = 0
    delivered_tokens_flagged: int = 0
    late_first_content_flagged: int = 0
    per_chunk_usage_records: int = 0
    streaming_checked_records: int = 0

    def add(self, check: OutputLengthRecordCheck) -> None:
        self.total += 1
        status = check.output_length_status
        self.status_counts[status.value] += 1
        if status == OutputLengthStatus.EXCLUDED:
            self.excluded_reasons[check.status_reason or "unknown"] += 1
            return
        if status == OutputLengthStatus.UNVERIFIED:
            self.unverified_reasons[check.status_reason or "unknown"] += 1
        self.content_tail_flagged += check.content_tail_flagged
        self.delivered_tokens_flagged += check.delivered_tokens_flagged
        self.late_first_content_flagged += check.late_first_content_flagged
        if check.delivered_output_tokens is not None:
            self.per_chunk_usage_records += 1
        if (
            check.content_tail_ms is not None
            or check.delivered_output_tokens is not None
        ):
            self.streaming_checked_records += 1

    @property
    def checked(self) -> int:
        return self.total - self.status_counts[OutputLengthStatus.EXCLUDED.value]

    def summarize(
        self,
        *,
        thresholds: OutputLengthThresholds,
        max_failure_ratio: float | None,
        max_late_first_content_ratio: float | None,
        warn_only: bool,
    ) -> OutputLengthCheckSummary:
        """Build the run summary and verdict.

        A gate applies when either scenario limit is set. Ungated runs use the
        default limits only to decide between 'pass' and 'warn'.
        """
        checked = self.checked
        failed = sum(
            self.status_counts[s.value] for s in OUTPUT_LENGTH_FAILURE_STATUSES
        )
        unverified = self.status_counts[OutputLengthStatus.UNVERIFIED.value]
        failure_share = failed / checked if checked else 0.0
        late_share = self.late_first_content_flagged / checked if checked else 0.0
        if self.per_chunk_usage_records == 0:
            signal = "content_tail"
        elif self.per_chunk_usage_records >= self.streaming_checked_records:
            signal = "per_chunk_usage+content_tail"
        else:
            signal = "mixed"

        gated = (
            max_failure_ratio is not None or max_late_first_content_ratio is not None
        )
        fail_limit = max_failure_ratio if gated else DEFAULT_WARN_FAILURE_RATIO
        late_limit = (
            max_late_first_content_ratio
            if gated
            else DEFAULT_WARN_LATE_FIRST_CONTENT_RATIO
        )

        reasons: list[str] = []
        if checked == 0 or unverified == checked:
            verdict = "no_data"
            if checked:
                reasons.append(
                    f"all {checked} checked records were unverified "
                    f"({dict(self.unverified_reasons)})"
                )
        else:
            if fail_limit is not None and failure_share > fail_limit:
                reasons.append(
                    f"{failed} of {checked} records ({failure_share:.2%}) failed the "
                    f"generated/delivered output-length check (limit {fail_limit:.2%}): "
                    f"short={self.status_counts['short']}, "
                    f"long={self.status_counts['long']}, "
                    f"content_stop={self.status_counts['content_stop']}"
                )
            if late_limit is not None and late_share > late_limit:
                reasons.append(
                    f"{self.late_first_content_flagged} of {checked} records "
                    f"({late_share:.2%}) received their first content more than "
                    f"{thresholds.first_content_gap_ms:g} ms after the first "
                    f"response byte (limit {late_limit:.2%})"
                )
            if not reasons:
                verdict = "pass"
            elif gated and not warn_only:
                verdict = "fail"
            else:
                verdict = "warn"

        return OutputLengthCheckSummary(
            total_records=self.total,
            checked_records=checked,
            status_counts={
                s.value: self.status_counts[s.value] for s in OutputLengthStatus
            },
            excluded_reasons=dict(self.excluded_reasons),
            unverified_reasons=dict(self.unverified_reasons),
            content_tail_flagged=self.content_tail_flagged,
            delivered_tokens_flagged=self.delivered_tokens_flagged,
            late_first_content_flagged=self.late_first_content_flagged,
            per_chunk_usage_records=self.per_chunk_usage_records,
            failed_records=failed,
            failure_share=failure_share,
            unverified_share=unverified / checked if checked else 0.0,
            late_first_content_share=late_share,
            signal=signal,
            thresholds=OutputLengthThresholdsInfo(
                generated_tolerance_tokens=thresholds.generated_tolerance_tokens,
                delivered_trailing_tokens=thresholds.delivered_trailing_tokens,
                content_tail_ratio=thresholds.content_tail_ratio,
                content_tail_min_ms=thresholds.content_tail_min_ms,
                first_content_gap_ms=thresholds.first_content_gap_ms,
                first_byte_max_ms=thresholds.first_byte_max_ms,
                max_failure_ratio=fail_limit,
                max_late_first_content_ratio=late_limit,
            ),
            gated=gated,
            warn_only=warn_only,
            verdict=verdict,
            failure_reasons=reasons,
        )
