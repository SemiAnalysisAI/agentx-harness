# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prometheus-based Ascend NPU telemetry collector.

Scrapes an NPU exporter (for example ``npu-exporter`` on port 8082) and maps
Ascend chip metrics onto ``TelemetryRecord`` fields. Any exporter exposing
the standard metric names works without code changes.

The collector also accepts a Prometheus query endpoint (``/api/v1/query``).
That mode is useful when the exporter is only reachable through a central
Prometheus/vmetrics service. The query endpoint URL carries the selector, so
the AgentX command line stays the same::

    --gpu-telemetry npu \
      'https://vmetrics.example/api/v1/query?nodes=node1,node2&interval=60'

or, with a full PromQL expression::

    --gpu-telemetry npu \
      'https://vmetrics.example/api/v1/query?query=npu_chip_info_power%7Bkubernetes_node%3D~%22node1%7Cnode2%22%7D&interval=60'

The NPU exporter reports **chip** power, not board or module power; the metric
header in the energy dashboard says so explicitly. Energy is derived from
``ascend_power`` by the energy-efficiency analyzer when the exporter provides
no cumulative counter.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any
from urllib.parse import parse_qs, parse_qsl, urlencode, urlparse, urlunparse

import orjson
from prometheus_client.parser import text_string_to_metric_families

from aiperf.common.environment import Environment
from aiperf.common.mixins import (
    BaseMetricsCollectorMixin,
    TErrorCallback,
    TRecordCallback,
)
from aiperf.common.mixins.base_metrics_collector_mixin import (
    FetchResult,
    HttpTraceTiming,
)
from aiperf.common.models import GpuMetadata, TelemetryMetrics, TelemetryRecord
from aiperf.gpu_telemetry.constants import (
    ASCEND_GPU_TELEMETRY_PLATFORM,
    ASCEND_TO_FIELD_MAPPING,
)

__all__ = ["NpuTelemetryCollector"]

# Label names observed across npu-exporter versions. The first match wins.
_INDEX_LABELS = ("id", "chip_id", "npu_id", "gpu")
_IDENTITY_LABELS = ("device_id", "uuid", "serial_number", "serial", "vdie_id")
_MODEL_LABELS = ("model_name", "modelName", "chip_name")
_HOSTNAME_LABELS = ("hostname", "Hostname", "kubernetes_node", "node")
_DEVICE_LABELS = ("device",)
_QUERY_PATH_SUFFIX = "/api/v1/query"
_CONSUMED_QUERY_PARAMS = frozenset({"query", "nodes", "node", "metric", "interval"})


def _first_label(labels: dict[str, str], names: tuple[str, ...]) -> str | None:
    for name in names:
        value = labels.get(name)
        if value:
            return value
    return None


def _finite_float(value: object) -> float | None:
    """Return ``value`` as a finite float, or ``None`` for a bad sample."""
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def _resolve_identities(
    labels_list: list[dict[str, str]], chip_index: int
) -> list[str]:
    """Resolve one stable identity per sample for a ``(node, chip_id)`` group.

    If an identity label has multiple values anywhere in the group, those
    values are distinct chips sharing the node-local id; prefer the most
    specific such discriminator, even if a more specific label is constant.
    Rows that omit the discriminator are matched to the one chip whose other
    labels match; otherwise they get a separate key rather than collapsing the
    chips. When no identity label has multiple values, all rows are one chip;
    only labels present on every row determine the canonical gpu_uuid, so an
    optional metric's extra label cannot split the chip.
    """
    values_by_label: dict[str, set[str]] = {}
    for name in _IDENTITY_LABELS:
        values = {labels.get(name) for labels in labels_list if labels.get(name)}
        if values:
            values_by_label[name] = values

    discriminators = [
        name for name, values in values_by_label.items() if len(values) > 1
    ]
    if discriminators:
        discriminator = next(
            name for name in reversed(_IDENTITY_LABELS) if name in discriminators
        )
        chip_values: dict[tuple[str, str], set[str]] = {}
        for labels in labels_list:
            value = labels.get(discriminator)
            if not value:
                continue
            for name in _IDENTITY_LABELS:
                if name != discriminator and labels.get(name):
                    chip_values.setdefault((name, labels[name]), set()).add(value)

        resolved: list[str] = []
        for row_index, labels in enumerate(labels_list):
            value = labels.get(discriminator)
            if value:
                resolved.append(value)
                continue
            candidates: set[str] | None = None
            for name in _IDENTITY_LABELS:
                if name == discriminator or not labels.get(name):
                    continue
                matched = chip_values.get((name, labels[name]), set())
                candidates = set(matched) if candidates is None else candidates & matched
            if candidates is not None and len(candidates) == 1:
                resolved.append(next(iter(candidates)))
                continue
            present = ";".join(
                f"{name}={labels[name]}"
                for name in reversed(_IDENTITY_LABELS)
                if labels.get(name)
            )
            resolved.append(present or f"NPU-{chip_index}-{row_index}")
        return resolved

    common = [
        name for name in _IDENTITY_LABELS
        if all(labels.get(name) for labels in labels_list)
    ]
    chosen = next(
        (name for name in reversed(_IDENTITY_LABELS) if name in common), None
    )
    if chosen is None:
        return [f"NPU-{chip_index}"] * len(labels_list)
    return [labels.get(chosen) or f"NPU-{chip_index}" for labels in labels_list]


def _value_in_range(field_name: str, value: float) -> bool:
    """Reject only out-of-range Ascend fields instead of aborting a whole scrape."""
    if field_name == "ascend_power":
        return value >= 0.0
    if field_name == "ascend_temperature":
        return value >= -273.15
    if field_name == "ascend_aicore_utilization":
        return 0.0 <= value <= 100.0
    return True


def _is_prometheus_query_url(url: str) -> bool:
    """Return True for a Prometheus HTTP API query endpoint."""
    return urlparse(url).path.rstrip("/").endswith(_QUERY_PATH_SUFFIX)


def _selector_query(params: dict[str, list[str]]) -> str:
    """Build a PromQL selector from the ``nodes``/``metric`` URL parameters."""
    nodes_raw = params.get("nodes") or params.get("node") or []
    nodes = [
        node.strip() for value in nodes_raw for node in value.split(",") if node.strip()
    ]
    if not nodes:
        raise ValueError(
            "Prometheus NPU query URL must include a 'query' or 'nodes' "
            "selector so the run can be scoped to its NPU nodes"
        )
    node_pattern = "|".join(nodes)
    metric = (params.get("metric") or [""])[0].strip()
    if metric:
        return f'{metric}{{kubernetes_node=~"{node_pattern}"}}'
    # With no explicit metric, query every mapped Ascend chip metric so the
    # nodes shorthand returns power, temperature and AICore utilization.
    metric_pattern = "|".join(ASCEND_TO_FIELD_MAPPING)
    return f'{{__name__=~"{metric_pattern}", kubernetes_node=~"{node_pattern}"}}'


def _parse_interval(params: dict[str, list[str]]) -> float | None:
    interval_raw = (params.get("interval") or [None])[0]
    if interval_raw in (None, ""):
        return None
    try:
        interval = float(interval_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid interval in NPU query URL: {interval_raw!r}"
        ) from exc
    if not 0.01 <= interval <= 300.0:
        raise ValueError(f"interval in NPU query URL must be 0.01..300s: {interval}")
    return interval


def _build_query_url(url: str) -> tuple[str, float | None]:
    """Normalize a Prometheus query URL and return ``(url, interval_seconds)``.

    Supported URL shapes:
      * ``.../api/v1/query?query=<promql>&interval=60``
      * ``.../api/v1/query?nodes=node1,node2&interval=60``
      * ``.../api/v1/query?nodes=node1,node2&metric=npu_chip_info_power``

    ``interval`` is consumed by the collector and stripped from the HTTP
    request. ``query`` or ``nodes`` is required so the collector never
    accidentally pulls every NPU in the fleet. Parameters other than the
    consumed selector/cadence keys are preserved.
    """
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    query = (params.get("query") or [""])[0].strip()
    if not query:
        query = _selector_query(params)
    interval = _parse_interval(params)

    query_params = [
        (name, value)
        for name, value in parse_qsl(parsed.query, keep_blank_values=True)
        if name not in _CONSUMED_QUERY_PARAMS
    ]
    query_params.append(("query", query))
    normalized = urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            parsed.params,
            urlencode(query_params),
            parsed.fragment,
        )
    )
    return normalized, interval


def _candidate_specificity(rows: list[tuple[object, ...]]) -> int:
    """Count distinct identity labels present on a candidate chip's rows."""
    names = {
        name
        for row in rows
        for name in _IDENTITY_LABELS
        if isinstance(row[2], dict) and row[2].get(name)
    }
    return len(names)


def _parse_text_sample(sample: Any) -> tuple[str, int] | None:
    """Return ``(telemetry_field, chip_index)`` for a mapped, finite sample."""
    field_name = ASCEND_TO_FIELD_MAPPING.get(sample.name.removesuffix("_total"))
    if field_name is None:
        return None
    if not math.isfinite(sample.value):
        return None
    if not _value_in_range(field_name, sample.value):
        return None
    raw_index = _first_label(sample.labels, _INDEX_LABELS)
    if raw_index is None:
        return None
    try:
        chip_index = int(raw_index)
    except ValueError:
        return None
    return field_name, chip_index


def _text_gpu_metadata(
    labels: dict[str, str],
    *,
    gpu_index: int,
    chip_index: int,
    hostname: str | None,
    identity: str,
    gpu_uuid: str,
) -> GpuMetadata:
    return GpuMetadata(
        gpu_index=gpu_index,
        gpu_uuid=gpu_uuid,
        gpu_model_name=_first_label(labels, _MODEL_LABELS) or "Ascend NPU",
        device=_first_label(labels, _DEVICE_LABELS) or f"npu{chip_index}",
        hostname=hostname,
        platform=ASCEND_GPU_TELEMETRY_PLATFORM,
    )


def _query_gpu_metadata(
    metric: dict[str, str],
    *,
    node: str,
    raw_index: str,
    chip_index: int,
    chip_id: int,
    identity: str,
    gpu_uuid: str,
) -> GpuMetadata:
    return GpuMetadata(
        gpu_index=chip_index,
        gpu_uuid=gpu_uuid,
        gpu_model_name=_first_label(metric, _MODEL_LABELS) or "Ascend NPU",
        device=f"npu{chip_index}",
        hostname=node,
        platform=ASCEND_GPU_TELEMETRY_PLATFORM,
    )


def _parse_query_metric(
    item: object,
) -> tuple[str, dict[str, str], int, str, str | None] | None:
    """Return ``(field, metric_labels, chip_id, raw_id, node)`` for one sample."""
    if not isinstance(item, dict):
        return None
    metric = item.get("metric")
    if not isinstance(metric, dict):
        return None
    metric_name = metric.get("__name__", "")
    field_name = ASCEND_TO_FIELD_MAPPING.get(str(metric_name).removesuffix("_total"))
    if field_name is None:
        return None
    raw_index = _first_label(metric, _INDEX_LABELS)
    if raw_index is None:
        return None
    try:
        chip_id = int(raw_index)
    except ValueError:
        return None
    node = _first_label(metric, ("kubernetes_node", "node", "hostname", "Hostname"))
    return field_name, metric, chip_id, raw_index, node


def _parse_query_value(item: object) -> tuple[float, float] | None:
    """Return ``(value, source_timestamp_s)`` from a Prometheus vector item."""
    if not isinstance(item, dict):
        return None
    value = item.get("value")
    if not isinstance(value, list) or len(value) < 2:
        return None
    raw_value = _finite_float(value[1])
    if raw_value is None:
        return None
    source_ts = _finite_float(value[0])
    return raw_value, source_ts if source_ts is not None else 0.0


class NpuTelemetryCollector(BaseMetricsCollectorMixin[TelemetryRecord]):
    """Collects Ascend NPU metrics from an exporter or Prometheus query URL.

    Args:
        npu_url: NPU exporter ``/metrics`` URL or Prometheus ``/api/v1/query``
            URL carrying a ``query``/``nodes`` selector.
        collection_interval: Seconds between collections. A URL
            ``interval=...`` parameter takes precedence.
        reachability_timeout: Timeout in seconds for reachability checks.
        record_callback: Optional async callback receiving records.
        error_callback: Optional async callback receiving collection errors.
        collector_id: Unique collector identifier.
    """

    @classmethod
    def validate_environment(cls) -> None:
        """Remote HTTP collector — no local environment to validate."""

    def __init__(
        self,
        npu_url: str,
        *,
        collection_interval: float = Environment.GPU.COLLECTION_INTERVAL,
        reachability_timeout: float = Environment.GPU.REACHABILITY_TIMEOUT,
        record_callback: TRecordCallback | None = None,
        error_callback: TErrorCallback | None = None,
        collector_id: str = "npu_telemetry_collector",
    ) -> None:
        self._query_mode = _is_prometheus_query_url(npu_url)
        self._chip_registry: dict[tuple[str | None, int], list[dict[str, object]]] = {}
        if self._query_mode:
            npu_url, url_interval = _build_query_url(npu_url)
            if url_interval is not None:
                collection_interval = url_interval
        super().__init__(
            endpoint_url=npu_url,
            collection_interval=collection_interval,
            reachability_timeout=reachability_timeout,
            record_callback=record_callback,
            error_callback=error_callback,
            id=collector_id,
        )

    def _begin_scrape(self) -> None:
        for entries in self._chip_registry.values():
            for entry in entries:
                entry["claimed"] = False

    def _resolve_chip_uuid(
        self,
        *,
        kind: str,
        node: str | None,
        chip_id: int,
        identity: str,
        labels_list: list[dict[str, str]],
        base_index: int,
        raw_index: str,
    ) -> tuple[str, int]:
        """Return the persistent ``(gpu_uuid, gpu_index)`` for a candidate chip.

        A chip's UUID and index are assigned once and reused across scrapes. A
        later scrape that splits one known chip into two candidates (for example
        when a sibling die appears and exposes ``vdie_id``) keeps the old UUID
        for one matching candidate and allocates a new one for the other, rather
        than renaming both. Label matching uses every identity label observed on
        the chip, so optional labels appearing later do not change its UUID.
        """
        entries = self._chip_registry.setdefault((node, chip_id), [])
        candidate_labels: dict[str, str] = {}
        for labels in labels_list:
            for name in _IDENTITY_LABELS:
                value = labels.get(name)
                if value:
                    candidate_labels.setdefault(name, value)

        compatible: list[dict[str, object]] = []
        for entry in entries:
            if entry["claimed"]:
                continue
            entry_labels = entry["labels"]
            assert isinstance(entry_labels, dict)
            if not candidate_labels and not entry_labels:
                if entry["identity"] == identity:
                    compatible.append(entry)
                continue
            if not candidate_labels or not entry_labels:
                continue
            candidate_names = set(candidate_labels)
            entry_names = set(entry_labels)
            # Different label namespaces are not comparable. A row that
            # replaces the discriminator with other labels is not a partial
            # version of the stored chip and must not claim its UUID.
            if not (
                candidate_names <= entry_names
                or entry_names <= candidate_names
            ):
                continue
            if any(
                name in entry_labels and entry_labels[name] != value
                for name, value in candidate_labels.items()
            ):
                continue
            if candidate_names & entry_names:
                compatible.append(entry)

        best: dict[str, object] | None = None
        if len(compatible) == 1:
            best = compatible[0]
        elif compatible:
            # Prefer an entry whose known labels are fully covered by this
            # candidate; among those choose the most specific (largest label
            # set) match. A partial row therefore cannot claim a sibling.
            covered = [
                entry
                for entry in compatible
                if set(entry["labels"]) <= set(candidate_labels)
            ]
            if covered:
                max_labels = max(len(entry["labels"]) for entry in covered)
                top = [
                    entry for entry in covered
                    if len(entry["labels"]) == max_labels
                ]
                if len(top) == 1:
                    best = top[0]
            if best is None and candidate_labels:
                # Missing optional labels are acceptable only when exactly one
                # possible persistent chip exists.
                supersets = [
                    entry for entry in compatible
                    if set(candidate_labels) <= set(entry["labels"])
                ]
                if len(supersets) == 1:
                    best = supersets[0]

        if best is not None:
            best["claimed"] = True
            best["identity"] = identity
            best_labels = best["labels"]
            assert isinstance(best_labels, dict)
            for name, value in candidate_labels.items():
                best_labels.setdefault(name, value)
            return str(best["uuid"]), int(best["index"])

        if kind == "text":
            fallback = identity == f"NPU-{chip_id}"
            if fallback:
                uuid = f"{node}/{identity}" if node else identity
            elif node:
                uuid = f"{node}/{chip_id}/{identity}"
            else:
                uuid = f"{chip_id}/{identity}"
        else:
            uuid = (
                f"{node}/{raw_index}"
                if identity == f"NPU-{chip_id}"
                else f"{node}/{chip_id}/{identity}"
            )

        existing_uuids = {
            str(entry["uuid"])
            for group in self._chip_registry.values()
            for entry in group
        }
        if uuid in existing_uuids:
            suffix = 2
            while f"{uuid}#{suffix}" in existing_uuids:
                suffix += 1
            uuid = f"{uuid}#{suffix}"
        used_indices = {
            int(entry["index"])
            for group in self._chip_registry.values()
            for entry in group
        }
        index = base_index
        while index in used_indices:
            index += 1
        entries.append({
            "uuid": uuid,
            "index": index,
            "identity": identity,
            "labels": dict(candidate_labels),
            "claimed": True,
        })
        return uuid, index

    async def _fetch_metrics_text(self) -> FetchResult:
        """Fetch JSON from a Prometheus query endpoint.

        The base implementation intentionally rejects ``application/json`` so a
        ``/metrics`` parser does not loop on TRT-LLM-style payloads. Query mode
        expects JSON, so bypass that content-type guard.
        """
        if not self._query_mode:
            return await super()._fetch_metrics_text()

        if self.stop_requested:
            raise asyncio.CancelledError
        session = self._session
        if not session:
            raise RuntimeError("HTTP session not initialized")
        if session.closed:
            raise asyncio.CancelledError

        started = time.perf_counter_ns()
        async with session.get(self._endpoint_url) as response:
            response.raise_for_status()
            text = await response.text()
            content_type = response.headers.get("content-type")
        timing = HttpTraceTiming(
            start_perf_ns=started,
            first_byte_perf_ns=started,
            end_perf_ns=time.perf_counter_ns(),
        )
        response_hash = hash(text)
        is_duplicate = response_hash == self._last_response_hash
        self._last_response_hash = response_hash
        return FetchResult(
            text=text,
            trace_timing=timing,
            is_duplicate=is_duplicate,
            content_type=content_type.lower() if content_type else None,
        )

    async def _collect_and_process_metrics(self) -> None:
        fetch_result = await self._fetch_metrics_text()
        # Emit a record even when the exporter body is byte-identical to the
        # previous scrape. Ascend power is integrated from gauge samples over
        # the profiling window, and an idle/steady card can otherwise have no
        # in-window samples at all.
        if self._query_mode:
            records = self._parse_query_to_records(fetch_result.text or "")
        else:
            records = self._parse_metrics_to_records(fetch_result.text or "")
        await self._send_records_via_callback(records)

    def _parse_metrics_to_records(self, metrics_data: str) -> list[TelemetryRecord]:
        """Parse Prometheus text into one record per NPU chip.

        Args:
            metrics_data: Raw ``/metrics`` body from the NPU exporter.

        Returns:
            One ``TelemetryRecord`` per chip with a valid power sample.
        """
        if not metrics_data.strip():
            return []

        self._begin_scrape()
        timestamp_ns = time.time_ns()
        raw_groups: dict[
            tuple[str | None, int], list[tuple[str, float, dict[str, str]]]
        ] = {}

        try:
            for family in text_string_to_metric_families(metrics_data):
                for sample in family.samples:
                    parsed = _parse_text_sample(sample)
                    if parsed is None:
                        continue
                    field_name, chip_index = parsed
                    hostname = _first_label(sample.labels, _HOSTNAME_LABELS)
                    raw_groups.setdefault((hostname, chip_index), []).append(
                        (field_name, sample.value, sample.labels)
                    )
        except ValueError as exc:
            self.warning(f"Failed to parse NPU Prometheus metrics: {exc}")
            return []

        samples: dict[str, dict[str, float]] = {}
        metadata: dict[str, GpuMetadata] = {}
        node_order: dict[str | None, int] = {}
        for (hostname, chip_index), entries in raw_groups.items():
            identities = _resolve_identities([entry[2] for entry in entries], chip_index)
            if hostname not in node_order:
                node_order[hostname] = len(node_order)
            base_index = (
                node_order[hostname] * 1000 + chip_index if hostname else chip_index
            )
            candidates: dict[str, list[tuple[str, float, dict[str, str]]]] = {}
            for entry, identity in zip(entries, identities):
                candidates.setdefault(identity, []).append(entry)
            for identity in sorted(
                candidates, key=lambda item: (-_candidate_specificity(candidates[item]), item)
            ):
                rows = candidates[identity]
                gpu_uuid, gpu_index = self._resolve_chip_uuid(
                    kind="text",
                    node=hostname,
                    chip_id=chip_index,
                    identity=identity,
                    labels_list=[row[2] for row in rows],
                    base_index=base_index,
                    raw_index=str(chip_index),
                )
                if gpu_uuid not in metadata:
                    metadata[gpu_uuid] = _text_gpu_metadata(
                        rows[0][2],
                        gpu_index=gpu_index,
                        chip_index=chip_index,
                        hostname=hostname,
                        identity=identity,
                        gpu_uuid=gpu_uuid,
                    )
                for field_name, value, _labels in rows:
                    samples.setdefault(gpu_uuid, {})[field_name] = value

        records: list[TelemetryRecord] = []
        for gpu_uuid, metrics in samples.items():
            if "ascend_power" not in metrics:
                continue
            records.append(
                TelemetryRecord(
                    timestamp_ns=timestamp_ns,
                    telemetry_source_url=self._display_url,
                    **metadata[gpu_uuid].model_dump(),
                    telemetry_data=TelemetryMetrics(**metrics),
                )
            )
        return records

    def _parse_query_to_records(self, payload: str) -> list[TelemetryRecord]:
        """Parse a Prometheus ``/api/v1/query`` JSON response into records.

        Multi-node responses are grouped by ``(node, chip_id)`` and then split
        only when an identity label actually distinguishes several chips. Chip
        UUIDs and synthetic gpu_index values are persisted across scrapes so a
        later label or sibling die cannot rename an existing series.
        """
        if not payload.strip():
            return []
        try:
            data = orjson.loads(payload)
        except (orjson.JSONDecodeError, ValueError) as exc:
            self.warning(f"Failed to parse NPU Prometheus query JSON: {exc}")
            return []
        if not isinstance(data, dict) or data.get("status") != "success":
            self.warning(f"Prometheus NPU query failed: {data}")
            return []
        payload_data = data.get("data")
        result = payload_data.get("result") if isinstance(payload_data, dict) else None
        if not isinstance(result, list):
            return []

        self._begin_scrape()
        timestamp_ns = time.time_ns()
        raw_groups: dict[
            tuple[str, int], list[tuple[str, float, dict[str, str], str]]
        ] = {}
        for item in result:
            parsed_metric = _parse_query_metric(item)
            parsed_value = _parse_query_value(item)
            if parsed_metric is None or parsed_value is None:
                continue
            field_name, metric, chip_id, raw_index, node_label = parsed_metric
            raw_value, _source_ts = parsed_value
            if not _value_in_range(field_name, raw_value):
                continue
            node = node_label or "unknown"
            raw_groups.setdefault((node, chip_id), []).append(
                (field_name, raw_value, metric, raw_index)
            )

        samples: dict[str, dict[str, float]] = {}
        metadata: dict[str, GpuMetadata] = {}
        node_order: dict[str, int] = {}
        for (node, chip_id), entries in raw_groups.items():
            identities = _resolve_identities([entry[2] for entry in entries], chip_id)
            if node not in node_order:
                node_order[node] = len(node_order)
            base_index = node_order[node] * 1000 + chip_id
            candidates: dict[str, list[tuple[str, float, dict[str, str], str]]] = {}
            for entry, identity in zip(entries, identities):
                candidates.setdefault(identity, []).append(entry)
            for identity in sorted(
                candidates, key=lambda item: (-_candidate_specificity(candidates[item]), item)
            ):
                rows = candidates[identity]
                gpu_uuid, gpu_index = self._resolve_chip_uuid(
                    kind="query",
                    node=node,
                    chip_id=chip_id,
                    identity=identity,
                    labels_list=[row[2] for row in rows],
                    base_index=base_index,
                    raw_index=rows[0][3],
                )
                if gpu_uuid not in metadata:
                    metadata[gpu_uuid] = _query_gpu_metadata(
                        rows[0][2],
                        node=node,
                        raw_index=rows[0][3],
                        chip_index=gpu_index,
                        chip_id=chip_id,
                        identity=identity,
                        gpu_uuid=gpu_uuid,
                    )
                for field_name, raw_value, _metric, _raw_index in rows:
                    samples.setdefault(gpu_uuid, {})[field_name] = raw_value

        records: list[TelemetryRecord] = []
        for gpu_uuid, metrics in samples.items():
            if "ascend_power" not in metrics:
                continue
            records.append(
                TelemetryRecord(
                    timestamp_ns=timestamp_ns,
                    telemetry_source_url=self._display_url,
                    **metadata[gpu_uuid].model_dump(),
                    telemetry_data=TelemetryMetrics(**metrics),
                )
            )
        return records
