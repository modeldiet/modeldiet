"""Check allocation tracing, RSS semantics and monitor lifetime."""

import threading
import tracemalloc
from types import SimpleNamespace

import pytest

from modeldiet.profiling import (
    MemoryMeasurement,
    ProcessRSSMeasurement,
    TracedAllocationMeasurement,
    memory,
)
from modeldiet.workloads import FunctionWorkload

MIB = 1024**2


class TestPythonAllocation:
    def test_observes_known_python_allocation(self):
        def allocate():
            assert tracemalloc.is_tracing()
            return bytearray(2 * MIB)

        result = TracedAllocationMeasurement().measure(FunctionWorkload(allocate))
        assert result["python_peak_mib"] >= 2
        assert not tracemalloc.is_tracing()

    def test_refuses_to_reset_external_tracing(self):
        tracemalloc.start()
        try:
            with pytest.raises(RuntimeError, match="already active"):
                TracedAllocationMeasurement().measure(FunctionWorkload(lambda: None))
            assert tracemalloc.is_tracing()
        finally:
            tracemalloc.stop()

    def test_reentrant_profile_does_not_stop_outer_tracing(self):
        measure = TracedAllocationMeasurement()

        def outer():
            with pytest.raises(RuntimeError, match="already tracing"):
                measure.measure(FunctionWorkload(lambda: None))
            assert tracemalloc.is_tracing()

        measure.measure(FunctionWorkload(outer))
        assert not tracemalloc.is_tracing()


class TestProcessRSS:
    def test_reports_signed_delta_and_a_sampled_peak(self, monkeypatch):
        observed = threading.Event()
        endpoints = iter([18 * MIB, 15 * MIB])

        def read():
            if threading.current_thread().name == "modeldiet-peak-rss-sampler":
                observed.set()
                return SimpleNamespace(rss=24 * MIB)
            return SimpleNamespace(rss=next(endpoints))

        monkeypatch.setattr(
            memory.psutil, "Process", lambda: SimpleNamespace(memory_info=read)
        )

        def execute():
            assert not tracemalloc.is_tracing()
            assert observed.wait(timeout=5)

        result = ProcessRSSMeasurement(sampling_interval_ms=1).measure(
            FunctionWorkload(execute)
        )
        assert result == {
            "rss_before_mib": 18,
            "rss_after_mib": 15,
            "rss_delta_mib": -3,
            "rss_peak_mib": 24,
            "rss_peak_increase_mib": 6,
        }
        assert all(
            t.name != "modeldiet-peak-rss-sampler" for t in threading.enumerate()
        )

    def test_peak_includes_endpoints(self, monkeypatch):
        endpoints = iter([3 * MIB, 7 * MIB])
        process = SimpleNamespace(
            memory_info=lambda: SimpleNamespace(rss=next(endpoints))
        )
        monkeypatch.setattr(memory.psutil, "Process", lambda: process)
        result = ProcessRSSMeasurement(sampling_interval_ms=10_000).measure(
            FunctionWorkload(lambda: None)
        )
        assert result["rss_peak_mib"] == 7
        assert result["rss_peak_increase_mib"] == 4

    def test_worker_errors_are_reported(self, monkeypatch):
        attempted = threading.Event()

        def read():
            if threading.current_thread().name == "modeldiet-peak-rss-sampler":
                attempted.set()
                raise OSError("RSS denied")
            return SimpleNamespace(rss=MIB)

        monkeypatch.setattr(
            memory.psutil, "Process", lambda: SimpleNamespace(memory_info=read)
        )

        def wait_for_sample():
            assert attempted.wait(timeout=5)

        with pytest.raises(RuntimeError, match="RSS monitor failed") as raised:
            ProcessRSSMeasurement(1).measure(FunctionWorkload(wait_for_sample))
        assert isinstance(raised.value.__cause__, OSError)

    @pytest.mark.parametrize("interval", [0, True, 1.5])
    def test_invalid_sampling_interval(self, interval):
        with pytest.raises(ValueError, match="sampling_interval_ms"):
            ProcessRSSMeasurement(interval)


class TestCombinedMemory:
    @pytest.mark.parametrize("fails", [False, True])
    def test_cleanup_on_success_and_error(self, fails):
        error = ValueError("from the workload")
        calls = []

        def execute():
            calls.append(tracemalloc.is_tracing())
            assert any(
                t.name == "modeldiet-peak-rss-sampler" for t in threading.enumerate()
            )
            if fails:
                raise error

        strategy = MemoryMeasurement()
        workload = FunctionWorkload(execute)
        if fails:
            with pytest.raises(ValueError) as raised:
                strategy.measure(workload)
            assert raised.value is error
        else:
            result = strategy.measure(workload)
            assert result["rss_peak_mib"] >= result["rss_after_mib"] > 0
            assert result["python_peak_mib"] >= 0
        assert calls == [True]
        assert not tracemalloc.is_tracing()
        assert all(
            t.name != "modeldiet-peak-rss-sampler" for t in threading.enumerate()
        )

    def test_requires_at_least_one_strategy(self):
        with pytest.raises(ValueError, match="Select"):
            MemoryMeasurement(trace_python=False, sample_rss=False)
