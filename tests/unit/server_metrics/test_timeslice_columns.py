# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Timeslice columns must export exactly what one model per slice exported."""

import base64
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import pytest
from pydantic import ValidationError
from pytest import param

from aiperf.common.enums import PrometheusMetricType
from aiperf.common.messages import Message, ProcessServerMetricsResultMessage
from aiperf.common.models import MetricSample, ProfileResults
from aiperf.common.models.server_metrics_models import (
    CounterMetricData,
    CounterTimeslice,
    GaugeMetricData,
    GaugeSeries,
    GaugeTimeslice,
    HistogramMetricData,
    HistogramSeries,
    HistogramTimeslice,
    ProcessServerMetricsResult,
    ServerMetricsEndpointInfo,
    ServerMetricsEndpointSummary,
    ServerMetricsResults,
    TimeRangeFilter,
)
from aiperf.common.models.timeslice_columns import TimesliceColumns, to_integer_column
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.plot.core.data_loader import DataLoader
from aiperf.plugin.enums import EndpointType
from aiperf.server_metrics.export_stats import _slice_means, compute_stats
from aiperf.server_metrics.json_exporter import ServerMetricsJsonExporter
from aiperf.server_metrics.storage import HistogramTimeSeries, ScalarTimeSeries
from tests.unit.conftest import create_exporter_config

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


def _results(series: dict) -> ServerMetricsResults:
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
    return ServerMetricsResults(
        endpoint_summaries={
            "a": ServerMetricsEndpointSummary(
                endpoint_url="a", info=info, metrics=metrics
            )
        },
        start_ns=0,
        end_ns=1,
    )


def _send(results: ServerMetricsResults) -> ServerMetricsResults:
    message = ProcessServerMetricsResultMessage(
        service_id="s",
        server_metrics_result=ProcessServerMetricsResult(results=results),
    )
    return Message.from_json(message.to_json_bytes()).server_metrics_result.results


def test_message_round_trip_keeps_columns_and_metric_types() -> None:
    results = _results(_all_series())
    decoded = _send(results)
    assert decoded.model_dump_json() == results.model_dump_json()
    metrics = results.endpoint_summaries["a"].metrics
    for name, data in decoded.endpoint_summaries["a"].metrics.items():
        assert type(data) is type(metrics[name])
        assert isinstance(data.series[0].timeslices, TimesliceColumns)


def test_plot_loader_reads_exported_columns(tmp_path: Path) -> None:
    series = _all_series()
    config = create_exporter_config(
        ProfileResults(records=[], completed=1, start_ns=0, end_ns=1),
        CLIConfig(
            model_names=["m"],
            endpoint_type=EndpointType.CHAT,
            artifact_directory=tmp_path,
        ),
        server_metrics_results=_send(_results(series)),
    )
    path = tmp_path / "server_metrics_export.json"
    path.write_text(ServerMetricsJsonExporter(config)._generate_content())
    frame, aggregated = DataLoader()._load_server_metrics_json(path)
    assert aggregated.keys() == series.keys()
    assert frame.groupby("metric_name").size().to_dict() == {
        name: len(data.timeslices) for name, data in series.items()
    }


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


def _gauge_columns(avg: list[float], **overrides: Any) -> TimesliceColumns:
    count = len(avg)
    fields = {
        "model": GaugeTimeslice,
        "start_ns": np.arange(count),
        "end_ns": np.arange(count) + 1,
        "is_complete": np.ones(count, np.bool_),
        "values": {
            "avg": np.array(avg),
            "min": np.zeros(count),
            "max": np.ones(count),
        },
    }
    return TimesliceColumns(**(fields | overrides))


@pytest.mark.parametrize(
    "count",
    [2**53, 2**62, 2**63 - 1024, 2**63, 2**63 + 2048, 2**64 - 2048],
)  # fmt: skip
def test_large_histogram_counts_stay_positive(count: int) -> None:
    series = compute_stats(
        PrometheusMetricType.HISTOGRAM,
        _histogram(
            [
                (0.0, 0.0, {"1": 5.0, "+Inf": 0.0}),
                (1.0, float(count), {"1": 6.0, "+Inf": float(count)}),
                (2.0, float(count), {"1": 0.0, "+Inf": float(count)}),
            ]
        ),
        _WINDOW,
        slice_duration=1.0,
    )
    decoded = TimesliceColumns.from_wire(
        HistogramTimeslice, orjson.loads(orjson.dumps(series.timeslices.to_wire()))
    )
    for columns in (series.timeslices, decoded):
        assert columns[0].count == count
        assert columns[0].buckets == {"1": 1, "+Inf": count}
        assert columns[1].buckets is None
        exported = orjson.loads(orjson.dumps(columns.to_json_fragment(0)))
        assert exported[0]["count"] == exported[0]["buckets"]["+Inf"] == count


def test_histogram_count_beyond_64_bits_is_rejected() -> None:
    with pytest.raises(ValueError, match="does not fit in 64 bits"):
        to_integer_column(np.array([1.0, 2.0**64]))
    assert to_integer_column(np.array([])).dtype == np.int64


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_values_are_rejected(value: float) -> None:
    with pytest.raises(ValueError, match="GaugeTimeslice avg must be finite"):
        _gauge_columns([1.0, value])
    wire = _gauge_columns([1.0, 2.0]).to_wire()
    data = base64.b64encode(np.array([1.0, value]).tobytes()).decode()
    wire["values"]["avg"] = ["<f8", data]
    with pytest.raises(ValidationError, match="avg must be finite"):
        GaugeSeries.model_validate({"timeslices": wire})


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
def test_overflow_from_finite_samples_is_rejected_when_computed() -> None:
    with pytest.raises(ValueError, match="GaugeTimeslice avg must be finite"):
        compute_stats(
            PrometheusMetricType.GAUGE,
            _scalar([1e308, 1.1e308, 1.2e308, 1.3e308]),
            _WINDOW,
            slice_duration=1.0,
        )
    series = ScalarTimeSeries()
    for t, value in ((0, 0.0), (_S, 0.0), (_S + 1, 1e300)):
        series.append(t, MetricSample(value=value))
    with pytest.raises(ValueError, match="CounterTimeslice rate must be finite"):
        compute_stats(
            PrometheusMetricType.COUNTER,
            series,
            TimeRangeFilter(start_ns=0, end_ns=_S + 1),
            slice_duration=1.0,
        )


def _set(path: str, value: Any) -> Callable[[dict], None]:
    def change(wire: dict) -> None:
        *parents, last = path.split(".")
        for key in parents:
            wire = wire[key]
        if value is None:
            del wire[last]
        else:
            wire[last] = value

    return change


@pytest.mark.parametrize(
    "change",
    [
        param(dict.clear, id="empty"),
        param(_set("start_ns", None), id="missing-key"),
        param(_set("extra", 1), id="unknown-key"),
        param(_set("end_ns", ""), id="empty-end"),
        param(_set("start_ns", ""), id="empty-start"),
        param(_set("end_ns", "AAAA"), id="partial-item"),
        param(_set("end_ns", "@@@@"), id="not-base64"),
        param(_set("end_ns", 3), id="not-a-string"),
        param(_set("is_complete", "AQ=="), id="short-flags"),
        param(_set("is_complete", "AgICAg=="), id="bad-flags"),
        param(_set("values", []), id="values-not-a-mapping"),
        param(_set("values.sum", None), id="missing-value"),
        param(_set("values.sum", ["<f8", ""]), id="short-value"),
        param(_set("values.sum", ["|O", ""]), id="object-dtype"),
        param(_set("values.sum", [["<f8"], ""]), id="dtype-not-a-string"),
        param(_set("values.sum", "<f8"), id="untyped-value"),
        param(_set("values.count", ["<f8", ""]), id="float-count"),
        param(_set("bucket_les", None), id="missing-bounds"),
        param(_set("bucket_les", []), id="no-bounds"),
        param(_set("bucket_les", ["1"]), id="too-few-bounds"),
        param(_set("bucket_les", [1, 2]), id="bounds-not-strings"),
        param(_set("buckets", ["<i8", ""]), id="short-buckets"),
        param(_set("has_buckets", ""), id="short-has-buckets"),
    ],
)  # fmt: skip
def test_malformed_columns_raise_validation_error(
    change: Callable[[dict], None],
) -> None:
    wire = _all_series()["histogram"].timeslices.to_wire()
    HistogramSeries.model_validate({"timeslices": wire})
    change(wire)
    with pytest.raises(ValidationError):
        HistogramSeries.model_validate({"timeslices": wire})


def test_gauge_columns_reject_buckets() -> None:
    wire = _gauge_columns([1.0]).to_wire()
    wire |= {"bucket_les": ["1"], "buckets": ["<i8", ""], "has_buckets": ""}
    with pytest.raises(ValidationError, match="malformed GaugeTimeslice columns"):
        GaugeSeries.model_validate({"timeslices": wire})


def test_uneven_columns_are_rejected_when_built() -> None:
    with pytest.raises(ValueError, match="end_ns has shape"):
        _gauge_columns([1.0, 2.0], end_ns=np.arange(1))
    with pytest.raises(ValueError, match="needs both buckets and has_buckets"):
        _gauge_columns([1.0], has_buckets=np.ones(1, np.bool_))
    with pytest.raises(ValueError, match="avg has dtype"):
        _gauge_columns([1])
