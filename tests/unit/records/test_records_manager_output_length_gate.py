# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RecordsManager tally and AgentX gate for the per-request output-length check."""

from __future__ import annotations

import pytest

from aiperf.common.enums import CreditPhase
from aiperf.common.environment import Environment
from aiperf.common.models import ErrorDetails
from aiperf.common.models.output_length_models import (
    OutputLengthRecordCheck,
    OutputLengthStatus,
)
from aiperf.metrics.output_length_check import OutputLengthTally
from aiperf.plugin.enums import AccumulatorType
from aiperf.records.records_manager import RecordsManager
from tests.unit.post_processors.conftest import (
    create_metric_metadata,
    create_metric_records_data,
)
from tests.unit.records.test_records_manager_process_results import (
    _STUB_METRIC_RESULT,
    _make_manager_mock,
    _make_summary_accumulator,
)


def _check(status: str, **kwargs) -> OutputLengthRecordCheck:
    return OutputLengthRecordCheck(
        output_length_status=OutputLengthStatus(status),
        content_tail_ms=1.0,
        content_tail_flagged=status == "content_stop",
        late_first_content_flagged=status == "late_first_content",
        **kwargs,
    )


def _manager(scenario: str | None, **counts: int):
    acc = _make_summary_accumulator([_STUB_METRIC_RESULT])
    # Coverage gate stays out of the way: no duration-based phases.
    mgr = _make_manager_mock(accumulators={AccumulatorType.METRIC_RESULTS: acc})
    mgr._has_multiple_phase_instances.return_value = False
    mgr.run.cfg.scenario = scenario
    mgr.run.cfg.get_profiling_phases.return_value = []
    tally = OutputLengthTally()
    for status, n in counts.items():
        for _ in range(n):
            tally.add(_check(status))
    mgr._output_length_tally = tally
    return mgr


class TestOutputLengthGate:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("scenario", ["inferencex-agentx-mvp", "agentx"])
    async def test_content_stop_over_limit_fails_agentx_run(self, scenario) -> None:
        mgr = _manager(scenario, ok=990, content_stop=10)

        result = await mgr._process_results(
            phase=CreditPhase.PROFILING, cancelled=False
        )

        assert [e.type for e in result.fatal_errors] == ["OutputLengthCheckError"]
        assert "output_length_check_failed" in (
            result.results.runtime_submission_invalid_reasons
        )
        summary = result.results.output_length_check
        assert summary.verdict == "fail"
        assert summary.status_counts["content_stop"] == 10
        assert summary.gated is True
        # Artifacts are still produced: results are published, not withheld.
        assert result.results.records

    @pytest.mark.asyncio
    async def test_late_first_content_over_limit_fails_agentx_run(self) -> None:
        mgr = _manager("agentx", ok=97, late_first_content=3)

        result = await mgr._process_results(
            phase=CreditPhase.PROFILING, cancelled=False
        )

        assert [e.type for e in result.fatal_errors] == ["OutputLengthCheckError"]
        assert result.results.output_length_check.late_first_content_flagged == 3

    @pytest.mark.asyncio
    async def test_healthy_agentx_run_passes(self) -> None:
        mgr = _manager("agentx", ok=1000, excluded=20)

        result = await mgr._process_results(
            phase=CreditPhase.PROFILING, cancelled=False
        )

        assert result.fatal_errors == []
        assert result.results.runtime_submission_invalid_reasons == []
        assert result.results.output_length_check.verdict == "pass"

    @pytest.mark.asyncio
    async def test_warn_only_switch_downgrades_failure(self, monkeypatch) -> None:
        monkeypatch.setattr(Environment.AGENTX, "OUTPUT_LENGTH_CHECK_WARN_ONLY", True)
        mgr = _manager("agentx", ok=900, content_stop=100)

        result = await mgr._process_results(
            phase=CreditPhase.PROFILING, cancelled=False
        )

        assert result.fatal_errors == []
        assert result.results.runtime_submission_invalid_reasons == []
        assert result.results.output_length_check.verdict == "warn"
        assert result.results.output_length_check.warn_only is True
        mgr.warning.assert_called()

    @pytest.mark.asyncio
    async def test_non_scenario_run_only_warns(self) -> None:
        mgr = _manager(None, ok=900, content_stop=100)

        result = await mgr._process_results(
            phase=CreditPhase.PROFILING, cancelled=False
        )

        assert result.fatal_errors == []
        assert result.results.output_length_check.verdict == "warn"
        assert result.results.output_length_check.gated is False

    @pytest.mark.asyncio
    async def test_cancelled_run_is_not_gated(self) -> None:
        mgr = _manager("agentx", ok=900, content_stop=100)

        result = await mgr._process_results(phase=CreditPhase.PROFILING, cancelled=True)

        assert not any(e.type == "OutputLengthCheckError" for e in result.fatal_errors)

    @pytest.mark.asyncio
    async def test_no_verifiable_records_is_not_fatal(self) -> None:
        mgr = _manager("agentx", unverified=50)

        result = await mgr._process_results(
            phase=CreditPhase.PROFILING, cancelled=False
        )

        assert result.fatal_errors == []
        assert result.results.output_length_check.verdict == "no_data"


class TestTallyOutputLength:
    def _mgr(self):
        mgr = _make_manager_mock()
        mgr._output_length_tally = OutputLengthTally()
        return mgr

    def test_profiling_records_are_tallied(self) -> None:
        mgr = self._mgr()
        record = create_metric_records_data()
        record.output_length = _check("content_stop")

        RecordsManager._tally_output_length(mgr, record, CreditPhase.PROFILING)

        assert mgr._output_length_tally.status_counts["content_stop"] == 1

    def test_warmup_records_are_ignored(self) -> None:
        mgr = self._mgr()
        record = create_metric_records_data()
        record.output_length = _check("ok")

        RecordsManager._tally_output_length(mgr, record, CreditPhase.WARMUP)

        assert mgr._output_length_tally.total == 0

    @pytest.mark.parametrize(
        "error, cancelled, status, reason",
        [
            (ErrorDetails(type="E", message="boom"), False, "excluded", "error"),
            (None, True, "excluded", "cancelled"),
            (None, False, "unverified", "not_evaluated"),
        ],
    )  # fmt: skip
    def test_records_without_a_check_are_classified(
        self, error, cancelled, status, reason
    ) -> None:
        mgr = self._mgr()
        record = create_metric_records_data(error=error)
        record.metadata = create_metric_metadata().model_copy(
            update={"was_cancelled": cancelled}
        )

        RecordsManager._tally_output_length(mgr, record, CreditPhase.PROFILING)

        tally = mgr._output_length_tally
        assert tally.status_counts[status] == 1
        reasons = (
            tally.excluded_reasons if status == "excluded" else tally.unverified_reasons
        )
        assert reasons == {reason: 1}
