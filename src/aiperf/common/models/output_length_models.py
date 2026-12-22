# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-request output-length check models.

The check compares what the client received against the output cap the request
actually sent (the golden OSL). Server usage alone cannot catch a frontend that
stops forwarding text while the engine keeps decoding to the cap: usage still
equals the cap. The delivered-side signals (per-chunk usage at the last content
chunk, the content tail before HTTP completion, and the gap between the first
response byte and the first content) catch that case.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field, NonNegativeInt

from aiperf.common.enums.base_enums import CaseInsensitiveStrEnum
from aiperf.common.finite import FiniteFloat
from aiperf.common.models.base_models import AIPerfBaseModel


class OutputLengthStatus(CaseInsensitiveStrEnum):
    """Outcome of the per-request output-length check."""

    OK = "ok"
    """Generated tokens match the sent cap and the client received the stream."""

    SHORT = "short"
    """The server generated fewer tokens than the sent cap under ignore_eos."""

    LONG = "long"
    """The server generated more tokens than the sent cap."""

    CONTENT_STOP = "content_stop"
    """Content stopped reaching the client before the server finished generating."""

    LATE_FIRST_CONTENT = "late_first_content"
    """The first content arrived at least one flush after the first response byte."""

    UNVERIFIED = "unverified"
    """A signal the check needs (sent cap, usage, timestamps) was missing."""

    EXCLUDED = "excluded"
    """Warmup, error, timeout, or cancelled request; not checked."""


def is_truthy_extra_input(value: Any) -> bool:
    """Interpret an ``--extra-inputs`` value (bool, number or string) as a flag."""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    if isinstance(value, (int, float)):
        return value != 0
    return False


OUTPUT_LENGTH_FAILURE_STATUSES: frozenset[OutputLengthStatus] = frozenset(
    {
        OutputLengthStatus.SHORT,
        OutputLengthStatus.LONG,
        OutputLengthStatus.CONTENT_STOP,
    }
)
"""Statuses counted against the generated/delivered failure share. Unverified
records are reported separately and do not count as failures."""


class OutputLengthRecordCheck(AIPerfBaseModel):
    """Output-length check result for one request, exported per record."""

    requested_osl: int | None = Field(
        ge=0,
        default=None,
        description="The output cap sent on the wire (max_tokens / "
        "max_completion_tokens / max_output_tokens). None when the request "
        "carried no cap.",
    )
    requested_osl_field: str | None = Field(
        default=None,
        description="Wire field the cap was read from, or 'payload_index' when "
        "the request was sent as pre-encoded bytes and the cap came from the "
        "dataset index built from those same bytes.",
    )
    ignore_eos: bool | None = Field(
        default=None,
        description="Whether ignore_eos was in effect for this request.",
    )
    finish_reason: str | None = Field(
        default=None,
        description="Final finish_reason reported by the server, when present.",
    )
    generated_output_tokens: int | None = Field(
        ge=0,
        default=None,
        description="Server-reported usage.completion_tokens.",
    )
    osl_shortfall_tokens: int | None = Field(
        default=None,
        description="requested_osl minus generated_output_tokens. Negative "
        "when the server generated more than the cap.",
    )
    delivered_output_tokens: int | None = Field(
        ge=0,
        default=None,
        description="Cumulative completion_tokens on the last content chunk, "
        "from per-chunk usage. None when the server does not report "
        "per-chunk usage.",
    )
    content_tail_ms: FiniteFloat | None = Field(
        default=None,
        description="HTTP response end minus the last content chunk, in ms.",
    )
    first_content_gap_ms: FiniteFloat | None = Field(
        default=None,
        description="First content chunk minus the first response byte, in ms.",
    )
    first_content_gap_scored: bool = Field(
        default=False,
        description="Whether first_content_gap_ms was scored. Requests whose "
        "first byte arrived after the first-byte limit are not scored, which "
        "drops keep-alive frames sent before prefill finishes.",
    )
    content_tail_flagged: bool = Field(
        default=False,
        description="Content tail exceeded both the ratio and absolute limits.",
    )
    delivered_tokens_flagged: bool = Field(
        default=False,
        description="Per-chunk usage shows content stopped before the final "
        "completion_tokens (beyond the trailing-token allowance).",
    )
    late_first_content_flagged: bool = Field(
        default=False,
        description="First-content gap exceeded the limit.",
    )
    output_length_status: OutputLengthStatus = Field(
        description="Overall status. Precedence: excluded, unverified (missing "
        "cap or usage), short/long, content_stop, unverified (missing "
        "timestamps), late_first_content, ok.",
    )
    status_reason: str | None = Field(
        default=None,
        description="Why the record is excluded or unverified.",
    )


class OutputLengthThresholdsInfo(AIPerfBaseModel):
    """Thresholds the check used, recorded in the summary for reproducibility."""

    generated_tolerance_tokens: int = Field(ge=0)
    delivered_trailing_tokens: int = Field(ge=0)
    content_tail_ratio: float = Field(ge=0.0, le=1.0)
    content_tail_min_ms: FiniteFloat = Field(ge=0.0)
    first_content_gap_ms: FiniteFloat = Field(ge=0.0)
    first_byte_max_ms: FiniteFloat = Field(ge=0.0)
    max_failure_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    max_late_first_content_ratio: float | None = Field(default=None, ge=0.0, le=1.0)


class OutputLengthCheckSummary(AIPerfBaseModel):
    """Run-level output-length check summary (profiling records only)."""

    total_records: int = Field(
        ge=0, default=0, description="Profiling records seen, including exclusions."
    )
    checked_records: int = Field(
        ge=0, default=0, description="Profiling records not excluded."
    )
    status_counts: dict[str, NonNegativeInt] = Field(
        default_factory=dict, description="Record count per output_length_status."
    )
    excluded_reasons: dict[str, NonNegativeInt] = Field(
        default_factory=dict, description="Excluded record count per reason."
    )
    unverified_reasons: dict[str, NonNegativeInt] = Field(
        default_factory=dict, description="Unverified record count per reason."
    )
    content_tail_flagged: int = Field(
        ge=0, default=0, description="Records whose content tail exceeded the limits."
    )
    delivered_tokens_flagged: int = Field(
        ge=0,
        default=0,
        description="Records where per-chunk usage showed content stopping early.",
    )
    late_first_content_flagged: int = Field(
        ge=0,
        default=0,
        description="Records whose first content arrived after the gap limit, "
        "counted regardless of the record's final status.",
    )
    per_chunk_usage_records: int = Field(
        ge=0,
        default=0,
        description="Checked records that carried per-chunk usage on the last "
        "content chunk (exact delivered-token signal).",
    )
    failed_records: int = Field(
        ge=0,
        default=0,
        description="Checked records with status short, long or content_stop.",
    )
    unverified_share: float = Field(
        ge=0.0, le=1.0, default=0.0, description="Unverified records / checked_records."
    )
    failure_share: float = Field(
        ge=0.0, le=1.0, default=0.0, description="failed_records / checked_records."
    )
    late_first_content_share: float = Field(
        ge=0.0,
        le=1.0,
        default=0.0,
        description="late_first_content_flagged / checked_records.",
    )
    signal: str = Field(
        default="content_tail",
        description="Delivered-side signal: 'per_chunk_usage+content_tail' when "
        "every checked streaming record carried per-chunk usage, "
        "'mixed' when only some did, otherwise 'content_tail'.",
    )
    thresholds: OutputLengthThresholdsInfo | None = Field(
        default=None, description="Thresholds used for this run."
    )
    gated: bool = Field(
        default=False,
        description="Whether a scenario gate applied to this run.",
    )
    warn_only: bool = Field(
        default=False,
        description="Whether the gate was downgraded to a warning by environment.",
    )
    verdict: str = Field(
        default="pass",
        description="'pass', 'fail' (gated run over a limit), 'warn' (over a "
        "limit on a warn-only or ungated run), or 'no_data' (no checked "
        "record could be verified). 'no_data' never fails the run.",
    )
    failure_reasons: list[str] = Field(
        default_factory=list,
        description="Human-readable reasons the verdict is not pass.",
    )
