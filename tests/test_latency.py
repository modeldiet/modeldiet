"""Check dedicated latency with a deterministic nanosecond clock."""

import tracemalloc

import pytest

from modeldiet.profiling import LatencyMeasurement, latency
from modeldiet.workloads import FunctionWorkload


class TestLatencyMeasurement:
    def test_timer_units_percentiles_warmup_and_repetitions(self, monkeypatch):
        ticks = iter([0, 4_000_000, 10_000_000, 11_000_000, 20_000_000, 22_000_000])
        monkeypatch.setattr(latency, "perf_counter_ns", lambda: next(ticks))
        traced = []
        workload = FunctionWorkload(lambda: traced.append(tracemalloc.is_tracing()))
        result = LatencyMeasurement(warmup=2, repetitions=3).measure(workload)
        assert traced == [False] * 5
        assert result == pytest.approx(
            {
                "mean_ms": 7 / 3,
                "p50_ms": 2,
                "p90_ms": 3.6,
                "p95_ms": 3.8,
                "p99_ms": 3.96,
                "execution_count": 3,
            }
        )

    def test_single_observation_percentiles_equal_latency(self, monkeypatch):
        ticks = iter([0, 1500])
        monkeypatch.setattr(latency, "perf_counter_ns", lambda: next(ticks))
        result = LatencyMeasurement(warmup=0).measure(FunctionWorkload(lambda: None))
        assert {value for key, value in result.items() if key.endswith("_ms")} == {
            0.0015
        }

    @pytest.mark.parametrize(
        "options, message",
        [
            ({"warmup": -1}, "warmup"),
            ({"warmup": 1.2}, "warmup"),
            ({"repetitions": 0}, "repetitions"),
            ({"repetitions": True}, "repetitions"),
        ],
    )
    def test_invalid_configurations(self, options, message):
        with pytest.raises(ValueError, match=message):
            LatencyMeasurement(**options)
