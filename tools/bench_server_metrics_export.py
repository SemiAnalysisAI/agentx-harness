#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Time the final server-metrics export for several worker counts.

Builds the shape of one 75-minute, 512-user AgentX run in memory: 6,520 series
per phase over 24 endpoints and 20,209,290 one-second timeslices. Series,
slice and histogram-bucket counts per metric type are exact. Lengths are
averaged within a type, and values are synthetic with a fixed seed.

Each run is a forked child that computes the statistics, serialises and parses
the bus message, and renders server_metrics_export.json without writing it.
Prints one JSON line per run. Linux only; needs an environment with aiperf's
dependencies and nothing else.

    python tools/bench_server_metrics_export.py
    python tools/bench_server_metrics_export.py --src OLD_CHECKOUT/src --scale 0.04

``--src`` picks the aiperf source tree. Trees without the worker setting run
once per repeat with ``"workers": null``. ``--scale`` keeps that fraction of
the series at full length.
"""

import argparse
import hashlib
import json
import logging
import os
import platform
import resource
import sys
import tempfile
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np

# type, buckets, profiling series, profiling slices, warmup series, warmup slices
SHAPE = [
    ("counter", 0, 1320, 5938256, 1096, 1152270),
    ("gauge", 0, 1504, 6769969, 1504, 2628300),
    ("histogram", 5, 4, 18005, 4, 6917),
    ("histogram", 6, 176, 792236, 176, 304505),
    ("histogram", 8, 64, 286827, 0, 0),
    ("histogram", 9, 48, 216064, 48, 82539),
    ("histogram", 13, 76, 340820, 12, 20768),
    ("histogram", 15, 16, 72020, 16, 27632),
    ("histogram", 16, 52, 233630, 20, 34869),
    ("histogram", 17, 144, 648192, 144, 248289),
    ("histogram", 18, 32, 143605, 0, 0),
    ("histogram", 22, 48, 215625, 16, 27952),
]
FULL_SERIES = sum(row[2] + row[4] for row in SHAPE)
FULL_RAM_GB = 30
START_NS = 1_790_000_000_000_000_000
WARMUP_SECONDS = 1800
SAMPLE_OFFSETS_NS = np.array([50, 385, 720], np.int64) * 10**6
# Measured on the real run: share of slices in which a series changes, and
# observations per changing slice, at these quantiles of the series.
QUANTILES = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
ACTIVE = {
    "gauge": [0, 0, 0, 0, 0.284, 0.721, 0.999],
    "counter": [0, 0.019, 0.059, 0.217, 0.301, 0.442, 0.992],
    "histogram": [0.021, 0.023, 0.041, 0.281, 0.422, 0.455, 0.996],
}
LOG10_OBSERVATIONS = [0, 0, 0.2, 0.6, 2, 5.3, 6]


def log(**fields) -> None:
    print(json.dumps(fields), flush=True)


def share(total: int, parts: int, index: int) -> int:
    return total // parts + (index < total % parts)


def build(scale: float):
    """Fill an accumulator with synthetic histories; returns it, the export
    context and the number of phase-series and slices."""
    from aiperf.common.accumulator_protocols import ExportContext
    from aiperf.common.enums import PrometheusMetricType
    from aiperf.config import BenchmarkRun
    from aiperf.config.flags.cli_config import CLIConfig
    from aiperf.config.flags.resolver import resolve_config
    from aiperf.plugin.enums import EndpointType
    from aiperf.server_metrics import storage
    from aiperf.server_metrics.accumulator import ServerMetricsAccumulator

    cli = CLIConfig(
        model_names=["bench"],
        endpoint_type=EndpointType.CHAT,
        urls=["http://bench:8000"],
        artifact_directory=tempfile.gettempdir(),
        request_count=10,
    )
    config = resolve_config(cli, None)
    run = BenchmarkRun(
        benchmark_id="bench",
        cfg=config.benchmark,
        artifact_dir=config.benchmark.artifacts.dir,
        random_seed=0,
        variables={},
    )
    accumulator = ServerMetricsAccumulator(run=run)
    accumulator._slice_duration = 1.0
    endpoints = accumulator._server_metrics_hierarchy.endpoints
    rng = np.random.default_rng(20260101)
    clocks: dict[tuple[int, int], tuple] = {}
    phase_series = slices = made = 0

    def clock(warmup: int, profiling: int) -> tuple:
        # Series of one length share their clock arrays, which saves about 1 GB.
        key = (warmup, profiling)
        if key not in clocks:
            seconds = np.concatenate(
                [np.arange(warmup), WARMUP_SECONDS + np.arange(profiling)]
            )
            stamps = START_NS + seconds[:, None] * 10**9 + SAMPLE_OFFSETS_NS
            codes = np.repeat(np.array([1, 2], np.int8), [3 * warmup, 3 * profiling])
            clocks[key] = (
                stamps.ravel(),
                codes,
                np.full(stamps.size, -1, np.int32),
            )
        return clocks[key]

    for kind, buckets, profiled, profiled_slices, warmed, warmed_slices in SHAPE:
        keep = max(1, round(profiled * scale))
        # Spread the kept series evenly over those with and without warmup.
        for index in np.unique(np.linspace(0, profiled - 1, keep).astype(int)).tolist():
            profiling = share(profiled_slices, profiled, index)
            warmup = share(warmed_slices, warmed, index) if index < warmed else 0
            count = warmup + profiling
            stamps, codes, indices = clock(warmup, profiling)
            size = 3 * count
            level = rng.random()
            active = rng.random(count) < np.interp(level, QUANTILES, ACTIVE[kind])
            if kind == "gauge":
                data = storage.ScalarTimeSeries()
                steps = np.repeat(np.cumsum(active * rng.integers(1, 9, count)), 3)
                values = (steps % 97).astype(np.float64)
                if index % 4 == 0:
                    values /= 96.0
                data._values = values
            else:
                volume = 10 ** np.interp(rng.random(), QUANTILES, LOG10_OBSERVATIONS)
                added = np.zeros((size, max(1, buckets)))
                per_bucket = rng.poisson(
                    max(1.0, volume) / added.shape[1], (count, added.shape[1])
                )
                per_bucket[:, 0] += 1
                added[1::3] = per_bucket * active[:, None]
                if kind == "counter":
                    data = storage.ScalarTimeSeries()
                    data._values = np.cumsum(added[:, 0])
                else:
                    data = storage.HistogramTimeSeries()
                    edges = [0.001 * 2.0**i for i in range(buckets - 1)]
                    data._bucket_les = (*map(str, edges), "+Inf")
                    centres = np.array([0.7 * edge for edge in (*edges, edges[-1] * 2)])
                    data._bucket_counts = np.cumsum(np.cumsum(added, 0), 1)
                    data._counts = data._bucket_counts[:, -1].copy()
                    data._sums = np.cumsum(added @ centres)
            data._timestamps, data._phase_codes, data._phase_indices = (
                stamps,
                codes,
                indices,
            )
            data._size = size
            url = f"http://worker-{made % 24}.invalid:6800/metrics"
            endpoint = endpoints.setdefault(url, storage.ServerMetricsTimeSeries())
            key = storage.ServerMetricKey(
                f"bench_{kind}_{buckets}_{index // 200}",
                tuple((f"label_{n}", f"value-{index}-{n}") for n in range(8)),
            )
            endpoint.metrics[key] = storage.ServerMetricEntry(
                PrometheusMetricType(kind), "Synthetic series", data
            )
            endpoint.first_fetch_ns = endpoint.first_update_ns = START_NS
            endpoint.last_fetch_ns = endpoint.last_update_ns = max(
                endpoint.last_update_ns, int(stamps[-1])
            )
            made += 1
            phase_series += 1 + (warmup > 0)
            slices += count
    warmup_end = START_NS + WARMUP_SECONDS * 10**9
    context = ExportContext(
        start_ns=warmup_end,
        end_ns=warmup_end + 4500 * 10**9,
        warmup_start_ns=START_NS,
        warmup_end_ns=warmup_end - 1,
    )
    return accumulator, context, phase_series, slices


def measure(accumulator, context, expected_slices: int) -> dict:
    """Run the export once in this process and time each step."""
    from aiperf.common.messages import Message, ProcessServerMetricsResultMessage
    from aiperf.common.models import ProfileResults
    from aiperf.common.models.server_metrics_models import ProcessServerMetricsResult
    from aiperf.exporters.exporter_config import ExporterConfig
    from aiperf.server_metrics.json_exporter import ServerMetricsJsonExporter

    seconds: dict[str, float] = {}

    def timed(step, func):
        begin = time.perf_counter()
        value = func()
        seconds[step] = round(time.perf_counter() - begin, 3)
        return value

    begin = time.perf_counter()
    results = timed("compute", lambda: accumulator._build_export_results(context))
    message = ProcessServerMetricsResultMessage(
        service_id="bench",
        server_metrics_result=ProcessServerMetricsResult(results=results),
    )
    wire = timed("serialise", message.to_json_bytes)
    del results, message
    wire_bytes = len(wire)
    parsed = timed("parse", partial(Message.from_json, wire))
    del wire
    results = parsed.server_metrics_result.results
    exporter = ServerMetricsJsonExporter(
        ExporterConfig(
            results=ProfileResults(records=[], completed=1, start_ns=1, end_ns=2),
            cfg=accumulator.run.cfg,
            telemetry_results=None,
            server_metrics_results=results,
        )
    )
    text = timed("render", exporter._generate_content)
    wall = time.perf_counter() - begin

    slices = sum(
        len(series.timeslices or ())
        for summaries in (results.endpoint_summaries, results.warmup_endpoint_summaries)
        for summary in (summaries or {}).values()
        for metric in summary.metrics.values()
        for series in metric.series
    )
    if slices != expected_slices:
        raise RuntimeError(f"exported {slices} slices, expected {expected_slices}")
    digest = hashlib.sha256()
    for at in range(0, len(text), 1 << 24):
        digest.update(text[at : at + (1 << 24)].encode())
    return {
        "seconds": seconds,
        "wall_s": round(wall, 3),
        "wire_mb": round(wire_bytes / 1e6, 1),
        "json_mb": round(len(text) / 1e6, 1),
        "sha256": digest.hexdigest(),
    }


def tree_memory(pid: int) -> int:
    """Bytes used by a process and its descendants, shared pages counted once."""
    total, pending = 0, [pid]
    while pending:
        pid = pending.pop()
        try:
            rollup = Path(f"/proc/{pid}/smaps_rollup").read_text()
            total += int(rollup.split("\nPss:")[1].split()[0]) * 1024
            for task in Path(f"/proc/{pid}/task").iterdir():
                pending += map(int, (task / "children").read_text().split())
        except (OSError, IndexError):
            continue  # exited meanwhile, or the kernel lacks the file
    return total


def run_child(workers: int | None, accumulator, context, slices: int) -> dict:
    """Measure in a forked child so that every run starts from the same memory."""
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        status = 1
        try:
            os.close(read_fd)
            result = {}
            if workers is not None:
                from aiperf.common.environment import Environment
                from aiperf.server_metrics.forked_map import resolve_workers

                Environment.SERVER_METRICS.EXPORT_WORKERS = workers
                result["workers_used"] = resolve_workers(1 << 30, "benchmark")
            result |= measure(accumulator, context, slices)
            usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            result["peak_rss_worker_gb"] = round(usage.ru_maxrss * 1024 / 1e9, 2)
            os.write(write_fd, json.dumps(result).encode())
            status = 0
        except BaseException:
            sys.excepthook(*sys.exc_info())
        finally:
            sys.stderr.flush()
            os._exit(status)
    os.close(write_fd)
    peak = 0
    while True:
        done, status, usage = os.wait4(pid, os.WNOHANG)
        if done:
            break
        peak = max(peak, tree_memory(pid))
        time.sleep(0.25)
    with os.fdopen(read_fd, "rb") as stream:
        payload = stream.read()
    if status or not payload:
        return {"error": f"run failed with wait status {status}"}
    return json.loads(payload) | {
        "peak_rss_main_gb": round(usage.ru_maxrss * 1024 / 1e9, 2),
        "peak_memory_all_gb": round(peak / 1e9, 2),
    }


def available_gb() -> float:
    """Free memory, limited by this process's cgroup where one is set."""
    lines = Path("/proc/meminfo").read_text().splitlines()
    free = next(int(x.split()[1]) * 1024 for x in lines if x.startswith("MemAvail"))
    try:
        group = Path("/proc/self/cgroup").read_text().split("::")[1].split("\n")[0]
        for part in (
            Path("/sys/fs/cgroup") / group.lstrip("/"),
            Path("/sys/fs/cgroup"),
        ):
            limit = (part / "memory.max").read_text().strip()
            if limit != "max":
                used = int((part / "memory.current").read_text())
                free = min(free, int(limit) - used)
    except (OSError, IndexError):
        pass
    return free / 1e9


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src", type=Path, default=Path(__file__).parents[1] / "src")
    parser.add_argument("--workers", default="1,0,2,4,8,16", help="0 picks the count")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scale", type=float, default=1.0, help="fraction of series")
    parser.add_argument(
        "--budget", type=float, default=540, help="start no run after this many seconds"
    )
    parser.add_argument("--force", action="store_true", help="skip the memory check")
    args = parser.parse_args()
    began = time.monotonic()
    sys.path.insert(0, str(args.src.resolve()))
    warnings.filterwarnings("ignore", ".*use of fork.*", DeprecationWarning)
    logging.disable(logging.INFO)  # keep warnings, such as a worker that failed

    import aiperf
    from aiperf.common.environment import Environment

    if not Path(aiperf.__file__).is_relative_to(args.src.resolve()):
        parser.error(f"aiperf came from {aiperf.__file__}, not from {args.src}")
    supported = hasattr(Environment.SERVER_METRICS, "EXPORT_WORKERS")
    cpus = len(os.sched_getaffinity(0))
    host = {
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "affinity": cpus,
        "scale": args.scale,
    }
    need = FULL_RAM_GB * args.scale + 1
    if supported and available_gb() < need and not args.force:
        log(event="abort", need_gb=need, available_gb=round(available_gb(), 1), **host)
        return 2

    accumulator, context, phase_series, slices = build(args.scale)
    log(
        event="start",
        src=str(args.src.resolve()),
        python=platform.python_version(),
        numpy=np.__version__,
        phase_series=phase_series,
        slices=slices,
        build_s=round(time.monotonic() - began, 1),
        available_gb=round(available_gb(), 1),
        **host,
    )
    counts: list[int | None] = [None]
    if supported:
        counts = [int(count) for count in args.workers.split(",")]
        for count in [count for count in counts if count > cpus]:
            log(event="skip", workers=count, reason=f"only {cpus} usable CPUs", **host)
            counts.remove(count)

    failed = False
    digests: set[str] = set()
    for repeat in range(1, args.repeats + 1):
        for count in counts:
            if time.monotonic() - began > args.budget:
                log(event="skip", workers=count, repeat=repeat, reason="time budget")
                continue
            result = run_child(count, accumulator, context, slices)
            failed |= "error" in result
            digests |= {result["sha256"]} if "sha256" in result else set()
            log(event="run", workers=count, repeat=repeat, **result, **host)
    identical = len(digests) == 1
    log(event="end", identical=identical, total_s=round(time.monotonic() - began, 1))
    return int(failed or not identical)


if __name__ == "__main__":
    sys.exit(main())
