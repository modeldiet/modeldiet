"""Independent Python allocation and process RSS measurements."""

import threading
import tracemalloc
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import psutil

from modeldiet.profiling.base import BaseMeasurement
from modeldiet.workloads.base import BaseWorkload

_BYTES_PER_MIB = 1024**2
_TRACE_LOCK = threading.Lock()


@contextmanager
def _trace_allocations() -> Iterator[None]:
    """Own one tracemalloc session without resetting anyone else's trace."""
    if not _TRACE_LOCK.acquire(blocking=False):
        raise RuntimeError("ModelDiet is already tracing allocations in this process")
    try:
        if tracemalloc.is_tracing():
            raise RuntimeError("tracemalloc is already active in this process")
        tracemalloc.start()
        try:
            yield
        finally:
            tracemalloc.stop()
    finally:
        _TRACE_LOCK.release()


class _RSSMonitor:
    """Record endpoint RSS and poll for a higher value between endpoints."""

    def __init__(self, sampling_interval_ms: int) -> None:
        self._process = psutil.Process()
        self._interval_s = sampling_interval_ms / 1000
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._poll, name="modeldiet-peak-rss-sampler", daemon=True
        )
        self._before = self.read()
        self._sampled_peak = self._before
        self._error: Exception | None = None

    def read(self) -> int:
        """Return the current resident set size in bytes."""
        return self._process.memory_info().rss

    def _poll(self) -> None:
        try:
            while not self._stop.wait(self._interval_s):
                self._sampled_peak = max(self._sampled_peak, self.read())
        except Exception as exc:
            self._error = exc

    def start(self) -> None:
        """Start periodic sampling."""
        self._thread.start()

    def stop(self) -> None:
        """Wake and join the sampler before accessing its observations."""
        self._stop.set()
        self._thread.join()

    def metrics(self, after: int) -> dict[str, float]:
        """Return process-wide RSS in MiB after sampling has stopped."""
        if self._error is not None:
            raise RuntimeError(f"RSS monitor failed: {self._error}") from self._error
        peak = max(self._before, after, self._sampled_peak)
        return {
            "rss_before_mib": self._before / _BYTES_PER_MIB,
            "rss_after_mib": after / _BYTES_PER_MIB,
            "rss_delta_mib": (after - self._before) / _BYTES_PER_MIB,
            "rss_peak_mib": peak / _BYTES_PER_MIB,
            "rss_peak_increase_mib": (peak - self._before) / _BYTES_PER_MIB,
        }


class MemoryMeasurement(BaseMeasurement):
    """Measure Python-traced allocations, process RSS, or both in one pass.

    Parameters
    ----------
    trace_python : bool, default=True
        Enable Python allocation tracing.
    sample_rss : bool, default=True
        Record whole-process RSS snapshots and periodic samples.
    sampling_interval_ms : int, default=5
        Requested interval between RSS samples.
    """

    name = "memory"

    def __init__(
        self,
        *,
        trace_python: bool = True,
        sample_rss: bool = True,
        sampling_interval_ms: int = 5,
    ) -> None:
        if not trace_python and not sample_rss:
            raise ValueError("Select at least one memory strategy")
        if type(sampling_interval_ms) is not int or sampling_interval_ms < 1:
            raise ValueError("sampling_interval_ms must be a positive integer")
        self.trace_python = trace_python
        self.sample_rss = sample_rss
        self.sampling_interval_ms = sampling_interval_ms

    def configuration(self) -> dict[str, Any]:
        """Return the memory strategies and sampling interval."""
        return {
            "trace_python": self.trace_python,
            "sample_rss": self.sample_rss,
            "sampling_interval_ms": self.sampling_interval_ms
            if self.sample_rss
            else None,
            "passes": 1,
        }

    def measure(self, workload: BaseWorkload) -> dict[str, Any]:
        """Record peak traced allocation and RSS metrics in MiB."""
        metrics: dict[str, Any] = {}
        monitor = _RSSMonitor(self.sampling_interval_ms) if self.sample_rss else None
        with ExitStack() as cleanup:
            if monitor is not None:
                monitor.start()
                cleanup.callback(monitor.stop)
            if self.trace_python:
                cleanup.enter_context(_trace_allocations())
            for invoke in workload.calls():
                invoke()
            if self.trace_python:
                _, peak = tracemalloc.get_traced_memory()
                metrics["python_peak_mib"] = peak / _BYTES_PER_MIB
            if monitor is not None:
                after = monitor.read()

        if monitor is not None:
            metrics.update(monitor.metrics(after))
        return metrics


class TracedAllocationMeasurement(MemoryMeasurement):
    """Measure peak Python-traced allocation independently of RSS."""

    name = "python_traced_allocation"

    def __init__(self) -> None:
        super().__init__(sample_rss=False)


class ProcessRSSMeasurement(MemoryMeasurement):
    """Measure process RSS endpoints and sampled peak without Python tracing."""

    name = "process_rss"

    def __init__(self, sampling_interval_ms: int = 5) -> None:
        super().__init__(trace_python=False, sampling_interval_ms=sampling_interval_ms)
