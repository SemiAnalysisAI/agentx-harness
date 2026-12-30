# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker processes must not change the export, its logs or its errors."""

import logging
import multiprocessing
import os
import signal
import time

import numpy as np
import pytest

from aiperf.common.constants import IS_LINUX
from aiperf.common.environment import Environment
from aiperf.server_metrics import forked_map as module
from aiperf.server_metrics.forked_map import forked_map, resolve_workers

linux_only = pytest.mark.skipif(not IS_LINUX, reason="workers are Linux only")


@pytest.mark.parametrize(
    ("setting", "cpus", "items", "expected"),
    [
        (1, 64, 1000, 1),
        (0, 64, 1000, 8),
        (0, 4, 1000, 4),
        (0, 64, 3, 3),
        (0, 64, 0, 1),
        (16, 64, 1000, 16),
        (16, 4, 1000, 4),
    ],
)  # fmt: skip
@linux_only
def test_resolve_workers(monkeypatch, setting, cpus, items, expected):
    monkeypatch.setattr(Environment.SERVER_METRICS, "EXPORT_WORKERS", setting)
    monkeypatch.setattr(module, "usable_cpus", lambda: cpus)
    assert resolve_workers(items, "test") == expected


def test_resolve_workers_logs_auto_pick(monkeypatch, caplog):
    monkeypatch.setattr(Environment.SERVER_METRICS, "EXPORT_WORKERS", 0)
    with caplog.at_level(logging.INFO):
        picked = resolve_workers(100, "render")
    assert f"render: {picked} worker(s) for 100 series (setting auto" in caplog.text


@linux_only
@pytest.mark.parametrize("workers", [1, 2, 3, 16])
@pytest.mark.parametrize("count", [0, 1, 5, 400])
def test_results_and_logs_keep_item_order(workers, count, caplog):
    def work(item):
        if item % 7 == 0:
            logging.getLogger("aiperf.test").warning("reset in %d", item)
        return {"parent": os.getpid(), "array": np.arange(item * 100)}

    results = forked_map(work, range(count), workers)

    assert [len(r["array"]) for r in results] == [i * 100 for i in range(count)]
    assert all(np.array_equal(r["array"], np.arange(len(r["array"]))) for r in results)
    forked = {r["parent"] for r in results} - {os.getpid()}
    assert bool(forked) == (workers > 1 and count > 1)
    assert [r.getMessage() for r in caplog.records] == [
        f"reset in {i}" for i in range(0, count, 7)
    ]


@linux_only
def test_workers_that_exit_before_the_first_read(monkeypatch):
    collect = module._collect

    def late_collect(fds, done):
        time.sleep(0.5)  # small results: every worker has exited by now
        collect(fds, done)

    monkeypatch.setattr(module, "_collect", late_collect)
    pids = forked_map(lambda _: os.getpid(), range(400), 16)
    assert len(pids) == 400
    assert os.getpid() not in pids


@linux_only
def test_killed_worker_is_covered_by_parent(caplog):
    parent = os.getpid()

    def work(item):
        if item == 5 and os.getpid() != parent:
            os.kill(os.getpid(), signal.SIGKILL)
        return item * 2

    assert forked_map(work, range(50), 2) == [i * 2 for i in range(50)]
    assert "computing the rest in this process" in caplog.text


@linux_only
def test_stalled_worker_is_stopped(monkeypatch):
    monkeypatch.setattr(module, "_STALL_SECONDS", 0.3)
    parent = os.getpid()

    def work(item):
        if item == 5 and os.getpid() != parent:
            time.sleep(60)
        return item

    begin = time.monotonic()
    assert forked_map(work, range(50), 2) == list(range(50))
    assert time.monotonic() - begin < 20


@linux_only
def test_exception_reaches_the_caller():
    def work(item):
        if item == 5:
            raise ValueError("bad series")
        return item

    with pytest.raises(ValueError, match="bad series"):
        forked_map(work, range(50), 2)


@linux_only
def test_no_process_or_descriptor_is_left():
    before = set(os.listdir("/proc/self/fd"))
    forked_map(lambda item: bytes(item * 5000), range(200), 4)
    assert set(os.listdir("/proc/self/fd")) == before
    with pytest.raises(ChildProcessError):
        while True:
            os.waitpid(-1, os.WNOHANG)


def _map_in_daemon(queue):
    queue.put(forked_map(lambda item: item + 1, range(20), 2))


@linux_only
def test_runs_inside_a_daemon_process():
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    process = context.Process(target=_map_in_daemon, args=(queue,), daemon=True)
    process.start()
    assert queue.get(timeout=30) == list(range(1, 21))
    process.join()
