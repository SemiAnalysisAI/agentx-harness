# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordered map over forked worker processes, for the final server-metrics export.

``multiprocessing`` refuses to start children from a daemon process, and the
server-metrics manager is one. Spawned children would also have to import
aiperf and receive a copy of every history. A plain fork shares the inputs, so
only the results travel, one pipe per worker.

Each worker sends its log records back with its results. The parent emits them
in item order, so logs and results do not depend on the worker count.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import pickle
import selectors
import signal
import struct
import time
import warnings
from collections.abc import Callable, Sequence
from contextlib import suppress
from typing import Any, TypeVar

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.constants import IS_LINUX
from aiperf.common.environment import Environment

_T = TypeVar("_T")
_R = TypeVar("_R")

_logger = AIPerfLogger(__name__)

AUTO_MAX_WORKERS = 8
"""Largest worker count that auto (0) picks, however many CPUs are usable."""

_CHUNKS_PER_WORKER = 8
_MAX_CHUNKS = 1024  # their ids fit in the smallest pipe buffer, one 4 KiB page
_PIPE_BYTES = 1024 * 1024
_STALL_SECONDS = 120.0
_CHUNK_ID = struct.Struct("<I")
_LENGTH = struct.Struct("<Q")


def usable_cpus() -> int:
    """CPUs this process may run on, honouring taskset, cpusets and Slurm."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def resolve_workers(items: int, step: str) -> int:
    """Turn the configured worker count into the one to use for ``items``."""
    requested = Environment.SERVER_METRICS.EXPORT_WORKERS
    cpus = usable_cpus()
    limit = min(requested or AUTO_MAX_WORKERS, cpus, items)
    workers = max(1, limit) if IS_LINUX else 1
    if requested != 1:
        _logger.info(
            f"Server metrics {step}: {workers} worker(s) for {items} series "
            f"(setting {requested or 'auto'}, {cpus} usable CPUs)"
        )
    return workers


def forked_map(func: Callable[[_T], _R], items: Sequence[_T], workers: int) -> list[_R]:
    """Return ``[func(item) for item in items]``, computed by forked workers.

    Falls back to computing here whatever a worker failed to deliver, so an
    exception from ``func`` reaches the caller as it would without workers.
    """
    if workers <= 1 or len(items) <= 1:
        return [func(item) for item in items]

    size = math.ceil(len(items) / min(workers * _CHUNKS_PER_WORKER, _MAX_CHUNKS))
    chunks = [items[i : i + size] for i in range(0, len(items), size)]
    done = _run_workers(func, chunks, workers)
    if len(done) < len(chunks):
        _logger.warning(
            f"Server metrics workers returned {len(done)} of {len(chunks)} parts; "
            "computing the rest in this process."
        )
    results: list[_R] = []
    for index, chunk in enumerate(chunks):
        if index in done:
            values, records = done.pop(index)
            for record in records:
                logging.getLogger(record.name).handle(record)
            results.extend(values)
        else:
            results.extend(func(item) for item in chunk)
    return results


def _run_workers(
    func: Callable[[Any], Any], chunks: list[Any], workers: int
) -> dict[int, tuple[list[Any], list[logging.LogRecord]]]:
    import fcntl  # not available on Windows, where resolve_workers returns 1

    # Workers take the next chunk id from one shared pipe; a 4-byte read is
    # never split between readers.
    task_read, task_write = os.pipe()
    os.write(task_write, b"".join(map(_CHUNK_ID.pack, range(len(chunks)))))
    pipes = [os.pipe() for _ in range(workers)]
    pids: list[int] = []
    done: dict[int, tuple[list[Any], list[logging.LogRecord]]] = {}
    try:
        for _, write_fd in pipes:
            with suppress(OSError):  # above the user's pipe limit
                fcntl.fcntl(write_fd, fcntl.F_SETPIPE_SZ, _PIPE_BYTES)
        for _, write_fd in pipes:
            pid = _fork()
            if pid == 0:
                # Holding no other pipe end means a dead parent ends the worker
                # at its next read or write.
                unused = {task_write, *(fd for pair in pipes for fd in pair)}
                _worker_main(
                    func,
                    chunks,
                    task_fd=task_read,
                    result_fd=write_fd,
                    unused_fds=unused - {write_fd},
                )
            pids.append(pid)
    except OSError as error:
        _logger.warning(f"Could not start every server metrics worker: {error!r}")
    finally:
        os.close(task_read)
        os.close(task_write)
        for _, write_fd in pipes:
            os.close(write_fd)
    try:
        _collect([read_fd for read_fd, _ in pipes], done)
    finally:
        for pid in pids:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        for pid in pids:
            with suppress(ChildProcessError):
                os.waitpid(pid, 0)
        for read_fd, _ in pipes:
            os.close(read_fd)
    return done


def _fork() -> int:
    """Fork without Python 3.12's warning about other threads.

    The child runs only NumPy, pickle and pipe calls, and never the loggers or
    locks those threads may hold. If it hangs anyway, ``_collect`` gives up on
    it and ``forked_map`` computes its share.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return os.fork()


def _worker_main(
    func: Callable[[Any], Any],
    chunks: list[Any],
    *,
    task_fd: int,
    result_fd: int,
    unused_fds: set[int],
) -> None:
    """Run chunks until none are left, then exit without interpreter teardown."""
    try:
        gc.freeze()  # collecting inherited objects would copy their pages
        for signum in (signal.SIGINT, signal.SIGTERM):
            with suppress(ValueError):  # not forked from the main thread
                signal.signal(signum, signal.SIG_DFL)
        for fd in unused_fds:
            os.close(fd)
        records: list[logging.LogRecord] = []
        # The inherited handlers may hold a lock or feed a thread that did not
        # survive the fork, so no record may reach them in this process.
        logging.Logger.handle = lambda _, record: records.append(record)  # type: ignore[method-assign]
        while chunk_id := os.read(task_fd, _CHUNK_ID.size):
            records.clear()
            values = [func(item) for item in chunks[_CHUNK_ID.unpack(chunk_id)[0]]]
            for record in records:
                record.msg, record.args = record.getMessage(), None
                record.exc_info = None
            _send(result_fd, chunk_id, (values, records))
        os._exit(0)
    except BaseException:  # noqa: BLE001 - never unwind into the parent's stack
        os._exit(1)


def _send(fd: int, chunk_id: bytes, payload: Any) -> None:
    """Write a chunk id, the part lengths, then the pickle and its raw arrays."""
    buffers: list[pickle.PickleBuffer] = []
    data = pickle.dumps(payload, protocol=5, buffer_callback=buffers.append)
    parts = [memoryview(data), *(buffer.raw() for buffer in buffers)]
    header = [chunk_id, _LENGTH.pack(len(parts))]
    header += [_LENGTH.pack(part.nbytes) for part in parts]
    for part in (memoryview(b"".join(header)), *parts):
        while part.nbytes:
            part = part[os.write(fd, part) :]


def _collect(
    fds: list[int], done: dict[int, tuple[list[Any], list[logging.LogRecord]]]
) -> None:
    """Read every worker's results until all pipes close or all of them stall."""
    with selectors.DefaultSelector() as selector:
        for fd in fds:
            os.set_blocking(fd, False)
            selector.register(fd, selectors.EVENT_READ, _receive(fd, done))
        deadline = time.monotonic() + _STALL_SECONDS
        while selector.get_map():
            ready = selector.select(timeout=max(0.0, deadline - time.monotonic()))
            if not ready:
                _logger.warning(
                    f"Server metrics workers sent nothing for {_STALL_SECONDS:.0f}s; "
                    "stopping them."
                )
                return
            deadline = time.monotonic() + _STALL_SECONDS
            for key, _ in ready:
                if next(key.data, None) is None:
                    selector.unregister(key.fd)


def _receive(
    fd: int, done: dict[int, tuple[list[Any], list[logging.LogRecord]]]
) -> Any:
    """Decode one worker's stream; yields True whenever it needs more data."""

    def fill(target: bytearray) -> Any:
        view = memoryview(target)
        while view.nbytes:
            try:
                count = os.readv(fd, [view])
            except BlockingIOError:
                yield True
                continue
            if not count:
                return False
            view = view[count:]
            if view.nbytes:
                yield True  # let the other workers' pipes drain too
        return True

    while True:
        header = bytearray(_CHUNK_ID.size + _LENGTH.size)
        if not (yield from fill(header)):
            return
        (chunk_id,) = _CHUNK_ID.unpack_from(header)
        (count,) = _LENGTH.unpack_from(header, _CHUNK_ID.size)
        lengths = bytearray(count * _LENGTH.size)
        if not (yield from fill(lengths)):
            return
        parts = [bytearray(length) for (length,) in _LENGTH.iter_unpack(lengths)]
        for part in parts:
            if not (yield from fill(part)):
                return
        done[chunk_id] = pickle.loads(parts[0], buffers=parts[1:])  # noqa: S301
