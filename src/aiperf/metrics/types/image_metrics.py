# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from aiperf.common.enums import (
    GenericMetricUnit,
    MetricConsoleGroup,
    MetricFlags,
    MetricOverTimeUnit,
)
from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import ParsedResponseRecord
from aiperf.metrics.base_record_metric import BaseRecordMetric
from aiperf.metrics.derived_sum_metric import DerivedSumMetric
from aiperf.metrics.metric_dicts import MetricRecordDict
from aiperf.metrics.types.request_latency_metric import RequestLatencyMetric


class NumImagesMetric(BaseRecordMetric[int]):
    """Number of images metric."""

    tag = "num_images"
    header = "Number of Images"
    short_header = "Num Images"
    unit = GenericMetricUnit.IMAGES
    flags = MetricFlags.SUPPORTS_IMAGE_ONLY
    console_group = MetricConsoleGroup.NONE

    def _parse_record(
        self, record: ParsedResponseRecord, record_metrics: MetricRecordDict
    ) -> int:
        """Read the image count from ``record.media_counts.images``.

        Computed once per record by the parser via the endpoint's single-pass
        ``extract_payload_inputs`` over the wire ``payload_bytes`` -- no
        re-parsing and no turns walking here (turns are a content-free stub on
        the payload-bytes fast path).
        """
        num_images = record.media_counts.images
        if num_images == 0:
            raise NoMetricValue("Record must have at least one image.")
        return num_images


class ImageThroughputMetric(BaseRecordMetric[float]):
    """Image throughput metric."""

    tag = "image_throughput"
    header = "Image Throughput"
    short_header = "Image Throughput"
    display_order = 860
    unit = MetricOverTimeUnit.IMAGES_PER_SECOND
    flags = MetricFlags.SUPPORTS_IMAGE_ONLY | MetricFlags.LARGER_IS_BETTER
    required_metrics = {
        NumImagesMetric.tag,
        RequestLatencyMetric.tag,
    }

    def _parse_record(
        self, record: ParsedResponseRecord, record_metrics: MetricRecordDict
    ) -> float:
        """Parse the image throughput from the record by dividing the number of images by the request latency."""
        num_images = record_metrics.get_or_raise(NumImagesMetric)
        request_latency_sec = record_metrics.get_converted_or_raise(
            RequestLatencyMetric, self.unit.time_unit
        )
        if request_latency_sec == 0:
            raise NoMetricValue("Request latency must be greater than 0.")
        return num_images / request_latency_sec


class ImageLatencyMetric(BaseRecordMetric[float]):
    """Image latency metric."""

    tag = "image_latency"
    header = "Image Latency"
    short_header = "Image Latency"
    display_order = 861
    unit = MetricOverTimeUnit.MS_PER_IMAGE
    flags = MetricFlags.SUPPORTS_IMAGE_ONLY
    required_metrics = {
        NumImagesMetric.tag,
        RequestLatencyMetric.tag,
    }

    def _parse_record(
        self, record: ParsedResponseRecord, record_metrics: MetricRecordDict
    ) -> float:
        """Parse the image latency from the record by dividing the request latency by the number of images."""
        num_images = record_metrics.get_or_raise(NumImagesMetric)
        request_latency_ms = record_metrics.get_converted_or_raise(
            RequestLatencyMetric, self.unit.time_unit
        )
        if num_images == 0:
            raise NoMetricValue("Number of images must be greater than 0.")
        return request_latency_ms / num_images


class ImageInputTokensMetric(BaseRecordMetric[int]):
    """Estimated input tokens taken by the request's images.

    Sum over the PNG data-URL images in the wire payload, each priced from
    its pixel size the way the dataset's ``image_client`` model counts it:
    ``ceil(w / 28) * ceil(h / 28)`` after Claude's resize limits for
    ``claude_code``, 1.2 tokens per 32 px patch for ``codex``. An estimate:
    the serving model's own image tokenization decides the real count.
    """

    tag = "image_input_tokens"
    header = "Image Input Tokens (est.)"
    short_header = "Image Tokens"
    unit = GenericMetricUnit.TOKENS
    flags = MetricFlags.SUPPORTS_IMAGE_ONLY
    console_group = MetricConsoleGroup.NONE

    def _parse_record(
        self, record: ParsedResponseRecord, record_metrics: MetricRecordDict
    ) -> int:
        image_tokens = record.media_counts.image_tokens
        if image_tokens == 0:
            raise NoMetricValue("Record has no image with an estimated token count.")
        return image_tokens


class TextInputTokensMetric(BaseRecordMetric[int]):
    """Input tokens left for text on a request that carries images.

    With server token counts the input count includes the images, so this is
    the input count minus ``image_input_tokens``. A client-side count already
    covers text only and is returned unchanged.
    """

    tag = "text_input_tokens"
    header = "Text Input Tokens"
    short_header = "Text Tokens"
    unit = GenericMetricUnit.TOKENS
    flags = MetricFlags.SUPPORTS_IMAGE_ONLY | MetricFlags.TOKENIZES_INPUT_ONLY
    console_group = MetricConsoleGroup.NONE

    def _parse_record(
        self, record: ParsedResponseRecord, record_metrics: MetricRecordDict
    ) -> int:
        image_tokens = record.media_counts.image_tokens
        if image_tokens == 0:
            raise NoMetricValue("Record has no image with an estimated token count.")
        if record.token_counts is None or record.token_counts.input is None:
            raise NoMetricValue("Input Token Count is not available for the record.")
        input_tokens = record.token_counts.input
        if record.media_counts.server_counted_input:
            return max(input_tokens - image_tokens, 0)
        return input_tokens


class TotalNumImagesMetric(DerivedSumMetric[int, NumImagesMetric]):
    """Total images sent across valid records."""

    tag = "total_num_images"
    header = "Total Number of Images"
    short_header = "Total Images"
    short_header_hide_unit = True
    console_group = MetricConsoleGroup.NONE


class TotalImageInputTokensMetric(DerivedSumMetric[int, ImageInputTokensMetric]):
    """Total estimated image input tokens across valid records."""

    tag = "total_image_input_tokens"
    header = "Total Image Input Tokens (est.)"
    short_header = "Total Image Tokens"
    short_header_hide_unit = True
    console_group = MetricConsoleGroup.NONE


class TotalTextInputTokensMetric(DerivedSumMetric[int, TextInputTokensMetric]):
    """Total text input tokens across valid records that carry images."""

    tag = "total_text_input_tokens"
    header = "Total Text Input Tokens"
    short_header = "Total Text Tokens"
    short_header_hide_unit = True
    console_group = MetricConsoleGroup.NONE
