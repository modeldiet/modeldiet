"""Timing for individual workload invocations."""

import math
from statistics import fmean, median
from time import perf_counter_ns
from typing import Any

from modeldiet.profiling.base import BaseMeasurement
from modeldiet.workloads.base import BaseWorkload


def percentile(sorted_values: list[float], fraction: float) -> float:
    """Interpolate a quantile of non-empty sorted values at fraction 0 to 1."""
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return sorted_values[lower] + (position - lower) * (
        sorted_values[upper] - sorted_values[lower]
    )


class LatencyMeasurement(BaseMeasurement):
    """Time each invocation in milliseconds without enabling memory tracing.

    Parameters
    ----------
    warmup : int, default=1
        Unmeasured calls of the first invocation before any timed pass.
    repetitions : int, default=1
        Number of full timed passes over the workload.
    """

    name = "latency"

    def __init__(self, warmup: int = 1, repetitions: int = 1) -> None:
        if type(warmup) is not int or warmup < 0:
            raise ValueError("warmup must be a non-negative integer")
        if type(repetitions) is not int or repetitions < 1:
            raise ValueError("repetitions must be a positive integer")
        self.warmup = warmup
        self.repetitions = repetitions

    def configuration(self) -> dict[str, Any]:
        """Return the warmup and measured pass counts."""
        return {"warmup": self.warmup, "repetitions": self.repetitions}

    def measure(self, workload: BaseWorkload) -> dict[str, Any]:
        """Return mean, median, percentiles and measured execution count."""
        for _ in range(self.warmup):
            next(workload.calls())()

        values_ms = []
        for _ in range(self.repetitions):
            for invoke in workload.calls():
                start = perf_counter_ns()
                invoke()
                values_ms.append((perf_counter_ns() - start) / 1_000_000)

        values_ms.sort()
        return {
            "mean_ms": fmean(values_ms),
            "p50_ms": median(values_ms),
            "p90_ms": percentile(values_ms, 0.90),
            "p95_ms": percentile(values_ms, 0.95),
            "p99_ms": percentile(values_ms, 0.99),
            "execution_count": len(values_ms),
        }
