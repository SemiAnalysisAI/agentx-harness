# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Timeslice columns must export exactly what one model per slice exported."""

import numpy as np
import orjson
import pytest

from aiperf.common.enums import PrometheusMetricType
from aiperf.common.messages import Message, ProcessServerMetricsResultMessage
from aiperf.common.models import MetricSample
from aiperf.common.models.server_metrics_models import (
    CounterMetricData,
    CounterTimeslice,
    GaugeMetricData,
    GaugeSeries,
    GaugeTimeslice,
    HistogramMetricData,
    HistogramTimeslice,
    ProcessServerMetricsResult,
    ServerMetricsEndpointInfo,
    ServerMetricsEndpointSummary,
    ServerMetricsResults,
    TimeRangeFilter,
)
from aiperf.common.models.timeslice_columns import TimesliceColumns
from aiperf.server_metrics.export_stats import _slice_means, compute_stats
from aiperf.server_metrics.storage import HistogramTimeSeries, ScalarTimeSeries

_S = 1_000_000_000
_WINDOW = TimeRangeFilter(start_ns=0, end_ns=3 * _S + _S // 2)


def _scalar(values: list[float]) -> ScalarTimeSeries:
    series = ScalarTimeSeries()
    for i, value in enumerate(values):
        series.append(i * _S // 2, MetricSample(value=value))
    return series


def _histogram(
    rows: list[tuple[float, float, dict[str, float]]],
) -> HistogramTimeSeries:
    series = HistogramTimeSeries()
    for i, (total, count, buckets) in enumerate(rows):
        series.append(i * _S, MetricSample(sum=total, count=count, buckets=buckets))
    return series


def _all_series() -> dict:
    gauge = compute_stats(
        PrometheusMetricType.GAUGE,
        _scalar([0.1, 0.2, 0.3, 4.0, 5.0, 6.5, 7.0, 8.0]),
        _WINDOW,
        slice_duration=1.0,
    )
    counter = compute_stats(
        PrometheusMetricType.COUNTER,
        _scalar([1.0, 2.0, 5.0, 0.0, 1.0, 9.0, 9.0, 9.5]),
        _WINDOW,
        slice_duration=1.0,
    )
    histogram = compute_stats(
        PrometheusMetricType.HISTOGRAM,
        _histogram(
            [
                (1.0, 1.0, {"0.1": 1.0, "+Inf": 1.0}),
                (3.0, 3.0, {"0.1": 2.0, "+Inf": 3.0}),
                (5.0, 5.0, {"+Inf": 5.0}),
                (6.0, 6.0, {"0.1": 3.0, "+Inf": 6.0}),
            ]
        ),
        _WINDOW,
        slice_duration=1.0,
    )
    return {"gauge": gauge, "counter": counter, "histogram": histogram}


def test_slice_means_match_np_mean_bit_for_bit() -> None:
    rng = np.random.default_rng(0)
    lengths = np.concatenate((np.arange(1, 140), rng.integers(1, 9, 500)))
    first = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    values = rng.normal(size=lengths.sum()) * 10.0 ** rng.integers(-9, 9, lengths.sum())
    expected = np.array(
        [np.mean(values[f : f + n]) for f, n in zip(first, lengths, strict=True)]
    )
    assert _slice_means(values, first, lengths).tobytes() == expected.tobytes()


def test_bucket_reset_drops_buckets_for_that_slice_only() -> None:
    slices = _all_series()["histogram"].timeslices
    assert [s.buckets for s in slices] == [
        {"0.1": 1, "+Inf": 2},
        None,
        {"0.1": 3, "+Inf": 1},
        {"0.1": 0, "+Inf": 0},
    ]
    assert [s.is_complete for s in slices] == [None, None, None, False]
    assert slices[-1].avg == 0.0


def test_histogram_total_reset_skips_slice() -> None:
    series = compute_stats(
        PrometheusMetricType.HISTOGRAM,
        _histogram([(5.0, 5.0, {}), (1.0, 1.0, {}), (6.0, 7.0, {}), (6.0, 8.0, {})]),
        _WINDOW,
        slice_duration=1.0,
    )
    assert [s.start_ns for s in series.timeslices] == [_S, 2 * _S, 3 * _S]
    assert [s.buckets for s in series.timeslices] == [None, None, None]


def test_gauge_skips_empty_slices() -> None:
    series = ScalarTimeSeries()
    for t, value in ((0, 1.0), (1, 2.0), (3 * _S, 3.0)):
        series.append(t, MetricSample(value=value))
    slices = compute_stats(
        PrometheusMetricType.GAUGE,
        series,
        TimeRangeFilter(start_ns=0, end_ns=3 * _S),
        slice_duration=1.0,
    ).timeslices
    assert [(s.start_ns, s.avg) for s in slices] == [(0, 1.5), (2 * _S, 3.0)]


@pytest.mark.parametrize("kind", ["gauge", "counter", "histogram"])
def test_fragment_matches_model_dump(kind: str) -> None:
    columns = _all_series()[kind].timeslices
    assert isinstance(columns, TimesliceColumns)
    models = [s.model_dump(mode="json", exclude_none=True) for s in columns]
    for depth in range(7):
        payload, expected = columns.to_json_fragment(depth), models
        for _ in range(depth):
            payload, expected = {"k": payload}, {"k": expected}
        assert orjson.dumps(payload, option=orjson.OPT_INDENT_2) == orjson.dumps(
            expected, option=orjson.OPT_INDENT_2
        )


def test_message_round_trip_keeps_columns_and_metric_types() -> None:
    series = _all_series()
    metrics = {
        "gauge": GaugeMetricData(description="", series=[series["gauge"]]),
        "counter": CounterMetricData(description="", series=[series["counter"]]),
        "histogram": HistogramMetricData(description="", series=[series["histogram"]]),
    }
    info = ServerMetricsEndpointInfo(
        total_fetches=1,
        first_fetch_ns=0,
        last_fetch_ns=1,
        avg_fetch_latency_ms=0.0,
        unique_updates=1,
        first_update_ns=0,
        last_update_ns=1,
        duration_seconds=0.0,
        avg_update_interval_ms=0.0,
    )
    results = ServerMetricsResults(
        endpoint_summaries={
            "a": ServerMetricsEndpointSummary(
                endpoint_url="a", info=info, metrics=metrics
            )
        },
        start_ns=0,
        end_ns=1,
    )
    message = ProcessServerMetricsResultMessage(
        service_id="s",
        server_metrics_result=ProcessServerMetricsResult(results=results),
    )
    decoded = Message.from_json(message.to_json_bytes()).server_metrics_result.results
    assert decoded.model_dump_json() == results.model_dump_json()
    for name, data in decoded.endpoint_summaries["a"].metrics.items():
        assert type(data) is type(metrics[name])
        assert isinstance(data.series[0].timeslices, TimesliceColumns)


def test_sequence_access_builds_models() -> None:
    columns = _all_series()["counter"].timeslices
    assert isinstance(columns[0], CounterTimeslice)
    assert columns[-1] == list(columns)[-1]
    assert columns[1:3] == list(columns)[1:3]
    with pytest.raises(IndexError):
        columns[len(columns)]


def test_columns_of_another_type_are_rejected() -> None:
    wire = _all_series()["histogram"].timeslices.to_wire()
    with pytest.raises(ValueError, match="GaugeTimeslice columns"):
        TimesliceColumns.from_wire(GaugeTimeslice, wire)
    with pytest.raises(ValueError, match="expected GaugeTimeslice columns"):
        GaugeSeries(timeslices=_all_series()["counter"].timeslices)
    assert TimesliceColumns.from_wire(HistogramTimeslice, wire)[0].count == 2
