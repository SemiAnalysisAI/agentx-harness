# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Column storage for server-metric timeslices.

A long run on many endpoints has tens of millions of timeslices. One Pydantic
object per slice is slow to build, send and export, so the final results hold
one array per field instead. ``TimesliceColumns`` still reads as a sequence of
timeslice models, and only builds a model when one is accessed.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Any

import numpy as np
import orjson
from numpy.typing import NDArray

if TYPE_CHECKING:
    from aiperf.common.models.server_metrics_models import BaseTimeslice

COLUMNAR_CONTEXT_KEY = "columnar_timeslices"
"""Serialization context key that keeps timeslices as columns (message bus only)."""

OMIT_COLUMNS_CONTEXT_KEY = "omit_timeslice_columns"
"""Serialization context key that dumps columns as None for the caller to fill in."""

_ROW_CHUNK = 4096


_BOUND_FIELDS = frozenset({"start_ns", "end_ns", "is_complete", "buckets"})
_INTEGER_DTYPES = frozenset({"<i8", "<u8"})
_FLOAT_DTYPES = frozenset({"<f8"})
_WIRE_KEYS = frozenset({"start_ns", "end_ns", "is_complete", "values"})
_BUCKET_WIRE_KEYS = frozenset({"bucket_les", "buckets", "has_buckets"})


def to_integer_column(values: NDArray[np.float64]) -> NDArray[Any]:
    """Truncate nonnegative ``values`` to integers, unsigned from ``2**63`` up."""
    top = values.max(initial=0.0)
    if not top < 2.0**64:
        raise ValueError(f"count {top!r} does not fit in 64 bits")
    return values.astype(np.int64 if top < 2.0**63 else np.uint64)


def _encode(array: NDArray[Any]) -> str:
    return base64.b64encode(array.tobytes()).decode("ascii")


def _encode_typed(array: NDArray[Any]) -> list[str]:
    return [array.dtype.str, _encode(array)]


def _decode(name: str, data: Any, dtype: str) -> NDArray[Any]:
    if not isinstance(data, str):
        raise ValueError(f"{name} must be a base64 string")
    return np.frombuffer(base64.b64decode(data, validate=True), dtype=dtype)


def _decode_flags(name: str, data: Any) -> NDArray[np.bool_]:
    flags = _decode(name, data, "|u1")
    if (flags > 1).any():
        raise ValueError(f"{name} must hold only 0 and 1")
    return flags.astype(np.bool_)


def _decode_typed(name: str, data: Any, dtypes: frozenset[str]) -> NDArray[Any]:
    if not isinstance(data, list) or len(data) != 2 or data[0] not in tuple(dtypes):
        raise ValueError(f"{name} must be [dtype, base64] with dtype {sorted(dtypes)}")
    return _decode(name, data[1], data[0])


def _value_dtypes(model: type[BaseTimeslice]) -> dict[str, frozenset[str]]:
    """Map each metric field of ``model`` to the column dtypes it may use."""
    return {
        name: _INTEGER_DTYPES if field.annotation is int else _FLOAT_DTYPES
        for name, field in model.model_fields.items()
        if name not in _BOUND_FIELDS
    }


@dataclass(frozen=True, slots=True, eq=False)
class TimesliceColumns(Sequence):
    """Read-only sequence of timeslices stored as one array per field.

    Building one checks that the columns fit the model, have equal lengths and
    hold only finite values, so the bus and the exporters need no further checks.
    """

    model: type[BaseTimeslice]
    """Timeslice model that each row represents."""

    start_ns: NDArray[np.int64]
    """Start of each slice in nanoseconds."""

    end_ns: NDArray[np.int64]
    """End of each slice in nanoseconds."""

    is_complete: NDArray[np.bool_]
    """False for slices shorter than the configured duration."""

    values: dict[str, NDArray[Any]]
    """Metric columns keyed by field name, in model order."""

    bucket_les: tuple[str, ...] = ()
    """Histogram bucket upper bounds, one per column of ``buckets``."""

    buckets: NDArray[Any] | None = None
    """Bucket count increases, one row per slice. None without buckets."""

    has_buckets: NDArray[np.bool_] | None = None
    """False for slices that export no buckets. Set whenever ``buckets`` is."""

    def __post_init__(self) -> None:
        name = self.model.__name__
        dtypes = _value_dtypes(self.model)
        if self.values.keys() != dtypes.keys():
            raise ValueError(
                f"{name} columns must be {sorted(dtypes)}, got {sorted(self.values)}"
            )
        for field, column in self.values.items():
            if column.dtype.str not in dtypes[field]:
                raise ValueError(f"{name} {field} has dtype {column.dtype}")
            if not np.isfinite(column).all():
                raise ValueError(f"{name} {field} must be finite")
        if (self.buckets is None) != (self.has_buckets is None):
            raise ValueError(f"{name} needs both buckets and has_buckets, or neither")

        rows = (len(self.start_ns),)
        columns = {
            "end_ns": self.end_ns,
            "is_complete": self.is_complete,
            **self.values,
        }
        shapes = {field: (column.shape, rows) for field, column in columns.items()}
        if self.buckets is not None:
            shapes["has_buckets"] = (self.has_buckets.shape, rows)
            shapes["buckets"] = (self.buckets.shape, (*rows, len(self.bucket_les)))
        for field, (shape, expected) in shapes.items():
            if shape != expected:
                raise ValueError(f"{name} {field} has shape {shape}, not {expected}")

    def __len__(self) -> int:
        return len(self.start_ns)

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("timeslice index out of range")
        return self.model(**next(self._rows(index, index + 1)))

    def __iter__(self) -> Iterator[BaseTimeslice]:
        return (self.model(**row) for row in self.rows())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence):
            return NotImplemented
        return len(self) == len(other) and all(
            a == b for a, b in zip(self, other, strict=True)
        )

    def rows(self) -> Iterator[dict[str, Any]]:
        """Yield each slice as a plain dict in export field order, without None."""
        for start in range(0, len(self), _ROW_CHUNK):
            yield from self._rows(start, min(start + _ROW_CHUNK, len(self)))

    def _rows(self, start: int, stop: int) -> Iterator[dict[str, Any]]:
        window = slice(start, stop)
        names = ("start_ns", "end_ns", *self.values)
        columns = [
            column[window].tolist()
            for column in (self.start_ns, self.end_ns, *self.values.values())
        ]
        rows = [
            dict(zip(names, row, strict=True)) for row in zip(*columns, strict=True)
        ]
        for i in np.flatnonzero(~self.is_complete[window]).tolist():
            # is_complete sits between the bounds and the values in the model.
            items = iter(rows[i].items())
            rows[i] = {**dict(islice(items, 2)), "is_complete": False, **dict(items)}
        if self.buckets is not None:
            for row, counts, present in zip(
                rows,
                self.buckets[window].tolist(),
                self.has_buckets[window].tolist(),
                strict=True,
            ):
                if present:
                    row["buckets"] = dict(zip(self.bucket_les, counts, strict=True))
        return iter(rows)

    def to_json_fragment(self, depth: int) -> orjson.Fragment:
        """Render as ``orjson.OPT_INDENT_2`` would for a list nested ``depth`` deep.

        orjson writes fragments verbatim, so the list is rendered inside
        ``depth`` single-item lists to pick up its indentation, then unwrapped.
        """
        payload: Any = list(self.rows())
        for _ in range(depth):
            payload = [payload]
        prefix = sum(2 + 2 * level for level in range(1, depth + 1))
        suffix = sum(2 + 2 * level for level in range(depth))
        rendered = orjson.dumps(payload, option=orjson.OPT_INDENT_2)
        return orjson.Fragment(rendered[prefix : len(rendered) - suffix])

    def to_wire(self) -> dict[str, Any]:
        """Encode the columns as base64 for the JSON message bus."""
        wire: dict[str, Any] = {
            "start_ns": _encode(self.start_ns),
            "end_ns": _encode(self.end_ns),
            "is_complete": _encode(self.is_complete),
            "values": {
                name: _encode_typed(column) for name, column in self.values.items()
            },
        }
        if self.buckets is not None:
            wire["bucket_les"] = list(self.bucket_les)
            wire["buckets"] = _encode_typed(self.buckets)
            wire["has_buckets"] = _encode(self.has_buckets)
        return wire

    @classmethod
    def from_wire(
        cls, model: type[BaseTimeslice], wire: dict[str, Any]
    ) -> TimesliceColumns:
        """Decode ``to_wire`` output, raising ``ValueError`` if it is malformed."""
        name = model.__name__
        allowed = [_WIRE_KEYS]
        if "buckets" in model.model_fields:
            allowed.append(_WIRE_KEYS | _BUCKET_WIRE_KEYS)
        if wire.keys() not in allowed or not isinstance(wire["values"], dict):
            raise ValueError(f"malformed {name} columns with keys {sorted(wire)}")

        dtypes = _value_dtypes(model)
        if wire["values"].keys() != dtypes.keys():
            raise ValueError(
                f"{name} columns must be {sorted(dtypes)}, got {sorted(wire['values'])}"
            )
        les: Any = wire.get("bucket_les", [])
        if not isinstance(les, list) or not all(isinstance(le, str) for le in les):
            raise ValueError(f"{name} bucket_les must be a list of strings")
        has_buckets = buckets = None
        if "buckets" in wire:
            if not les:
                raise ValueError(f"{name} buckets need at least one bound")
            has_buckets = _decode_flags("has_buckets", wire["has_buckets"])
            buckets = _decode_typed("buckets", wire["buckets"], _INTEGER_DTYPES)
            buckets = buckets.reshape(-1, len(les))
        return cls(
            model=model,
            start_ns=_decode("start_ns", wire["start_ns"], "<i8"),
            end_ns=_decode("end_ns", wire["end_ns"], "<i8"),
            is_complete=_decode_flags("is_complete", wire["is_complete"]),
            values={
                field: _decode_typed(field, data, dtypes[field])
                for field, data in wire["values"].items()
            },
            bucket_les=tuple(les),
            buckets=buckets,
            has_buckets=has_buckets,
        )
