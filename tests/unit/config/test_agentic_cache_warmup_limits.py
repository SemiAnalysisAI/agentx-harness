# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from pydantic import ValidationError
from pytest import param

from aiperf.cli_commands.profile import app
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.flags.resolver import resolve_config
from aiperf.config.loader.errors import ConfigurationError
from aiperf.config.phases import ConcurrencyPhase
from aiperf.timing.config import _build_agentic_warmup_config, _build_profiling_config
from aiperf.timing.request_cancellation import RequestCancellationConfig


@pytest.mark.parametrize(
    "text, expected",
    [
        param("4000", 4000, id="plain"),
        param("1.25K", 1250, id="fractional-k"),
        param("2k", 2000, id="lowercase-k"),
        param("60M", 60_000_000, id="million"),
        param("0.000001m", 1, id="one-token"),
    ],
)  # fmt: skip
def test_warmup_tpm_cli(text: str, expected: int) -> None:
    _, bound, _ = app.parse_args(
        ["--agentic-cache-warmup-tpm", text], exit_on_error=False, verbose=False
    )
    assert bound.arguments["cli_config"].agentic_cache_warmup_tpm == expected


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        True,
        1.5,
        "0K",
        "1.5",
        "0.0001K",
        "1.00000000000000000000000000001M",
        "NaNM",
        "1e999999K",
        "1G",
    ],
)
def test_warmup_tpm_invalid(value: object) -> None:
    with pytest.raises(ValidationError, match="agentic_cache_warmup_tpm"):
        CLIConfig(agentic_cache_warmup_tpm=value)


@pytest.mark.parametrize(
    "rate,tpm,ramp,expected_ramp",
    [
        param(None, None, None, None, id="disabled"),
        param(4.5, None, None, 60.0, id="rps-default-ramp"),
        param(None, 4000, None, 60.0, id="tpm-default-ramp"),
        param(4.5, 4000, 20.0, 20.0, id="both-explicit-ramp"),
    ],
)  # fmt: skip
def test_warmup_limits_only_apply_to_synthesized_phase(
    rate: float | None, tpm: int | None, ramp: float | None, expected_ramp: float | None
) -> None:
    phase = ConcurrencyPhase(
        name="profiling",
        type="concurrency",
        requests=100,
        concurrency=8,
        timing_mode="agentic_replay",
        warmup_requests_per_lane=10,
        agentic_cache_warmup_request_rate=rate,
        agentic_cache_warmup_tpm=tpm,
        agentic_cache_warmup_ramp_duration=ramp,
    )
    warmup = _build_agentic_warmup_config(phase)
    assert warmup.agentic_cache_warmup_request_rate == rate
    assert warmup.agentic_cache_warmup_tpm == tpm
    assert warmup.agentic_cache_warmup_ramp_duration_sec == expected_ramp
    profiling = _build_profiling_config(
        phase,
        default_cancellation=RequestCancellationConfig(),
        phase_index=0,
        profiling_index=0,
    )
    assert profiling.agentic_cache_warmup_request_rate is None
    assert profiling.agentic_cache_warmup_tpm is None
    assert profiling.agentic_cache_warmup_ramp_duration_sec is None


@pytest.mark.parametrize("fill_rate", [None, 2.0])
@pytest.mark.parametrize("regular_count", [None, 10])
def test_regular_warmup_rate_does_not_set_cache_fill_rate(
    fill_rate: float | None, regular_count: int | None
) -> None:
    flags = {"warmup_request_rate": 5.0}
    if regular_count is not None:
        flags["warmup_request_count"] = regular_count
        flags["warmup_request_rate_ramp_duration"] = 3.0
    if fill_rate is not None:
        flags["agentic_cache_warmup_request_rate"] = fill_rate
    config = resolve_config(
        CLIConfig(
            scenario="agentx",
            model_names=["test-model"],
            concurrency=50,
            public_dataset="semianalysis_cc_traces_weka_062126",
            **flags,
        )
    )
    phase = config.benchmark.get_profiling_phases()[0]
    warmup = _build_agentic_warmup_config(phase)
    assert warmup.request_rate is None
    assert warmup.agentic_cache_warmup_request_rate == fill_rate
    assert warmup.agentic_cache_warmup_ramp_duration_sec == (
        60.0 if fill_rate else None
    )


def test_warmup_limit_ambiguous_override_names_flag(tmp_path: Path) -> None:
    path = tmp_path / "multiple.yaml"
    path.write_text("""\
schemaVersion: "2.0"
benchmark:
  model: test-model
  endpoint: {url: 'http://localhost:8000', type: chat}
  dataset: {type: synthetic, entries: 100}
  phases:
    - {name: first, kind: profiling, type: concurrency, concurrency: 1, requests: 10}
    - {name: second, kind: profiling, type: concurrency, concurrency: 2, requests: 10}
""")
    with pytest.raises(ConfigurationError, match="--agentic-cache-warmup-tpm"):
        resolve_config(CLIConfig(agentic_cache_warmup_tpm="4K"), path)


def test_warmup_limits_cli_overrides_yaml(tmp_path: Path) -> None:
    path = tmp_path / "agentic.yaml"
    path.write_text("""\
schemaVersion: "2.0"
benchmark:
  model: test-model
  endpoint: {url: 'http://localhost:8000', type: chat}
  dataset: {type: synthetic, entries: 100}
  phases:
    type: concurrency
    concurrency: 8
    requests: 100
    timingMode: agentic_replay
    agenticCacheWarmupDuration: 120
    agenticCacheWarmupRequestRate: 2.5
    agenticCacheWarmupTpm: 1.5M
    agenticCacheWarmupRampDuration: 10
""")
    base = resolve_config(CLIConfig(), path)
    assert base.benchmark.phases[0].agentic_cache_warmup_tpm == 1_500_000
    cfg = resolve_config(
        CLIConfig(
            agentic_cache_warmup_request_rate=4.5,
            agentic_cache_warmup_tpm="4K",
            agentic_cache_warmup_ramp_duration=20.0,
        ),
        path,
    )
    phase = cfg.benchmark.get_profiling_phases()[0]
    assert phase.agentic_cache_warmup_request_rate == 4.5
    assert phase.agentic_cache_warmup_tpm == 4000
    assert phase.agentic_cache_warmup_ramp_duration == 20.0
