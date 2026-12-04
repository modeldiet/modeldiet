"""Public entry points for profiling Python functions and fitted models."""

import math
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from statistics import fmean, median, stdev
from time import perf_counter_ns
from typing import Any, Literal, ParamSpec, TypeVar

from modeldiet.profiling import (
    BaseMeasurement,
    LatencyMeasurement,
    MemoryMeasurement,
    ProcessRSSMeasurement,
    Profiler,
    TracedAllocationMeasurement,
)
from modeldiet.profiling.latency import percentile
from modeldiet.result import (
    AggregateMetricStatistics,
    ProfileResult,
    RepeatedProfileResult,
    RepeatedRunResult,
)
from modeldiet.workloads import EstimatorWorkload, FunctionWorkload

METRICS = ("latency", "memory", "python_traced_allocation", "process_rss")
ErrorPolicy = Literal["raise", "record"]
P = ParamSpec("P")
R = TypeVar("R")


def _select_measurements(
    metrics: Sequence[str], warmup: int, repetitions: int
) -> list[BaseMeasurement]:
    if isinstance(metrics, str) or not metrics:
        raise ValueError("metrics must be a non-empty sequence of metric names")
    if any(name not in METRICS for name in metrics):
        raise ValueError(f"metrics must be chosen from {', '.join(METRICS)}")
    if len(set(metrics)) != len(metrics):
        raise ValueError("metrics must not contain duplicates")

    strategies = {
        "latency": LatencyMeasurement(warmup, repetitions),
        "memory": MemoryMeasurement(),
        "python_traced_allocation": TracedAllocationMeasurement(),
        "process_rss": ProcessRSSMeasurement(),
    }
    return [strategies[name] for name in metrics]


def profile_callable(
    function: Callable[..., Any],
    args: Sequence[Any] = (),
    kwargs: Mapping[str, Any] | None = None,
    *,
    metrics: Sequence[str] = ("latency",),
    warmup: int = 0,
    repetitions: int = 1,
    allow_repeat: bool = False,
    include_environment: bool = False,
    on_error: ErrorPolicy = "raise",
) -> ProfileResult:
    """Profile a synchronous Python callable.

    Parameters
    ----------
    function : callable
        Callable to measure.
    args : sequence, optional
        Positional arguments to forward.
    kwargs : mapping, optional
        Keyword arguments to forward.
    metrics : sequence of str, default=("latency",)
        Strategy names. Each selected strategy makes its own pass.
    warmup : int, default=0
        Unmeasured first calls before the latency pass.
    repetitions : int, default=1
        Measured invocations for latency. Memory strategies each run once.
    allow_repeat : bool, default=False
        Permit a selection that invokes the function more than once.
    include_environment : bool, default=False
        Include host and library metadata.
    on_error : {"raise", "record"}, default="raise"
        Propagate errors or store them in the result.

    Returns
    -------
    ProfileResult
        Measurements for the supplied invocation.
    """
    selected = _select_measurements(metrics, warmup, repetitions)
    repeats_latency = "latency" in metrics and (warmup > 0 or repetitions > 1)
    if (len(selected) > 1 or repeats_latency) and not allow_repeat:
        raise ValueError("Set allow_repeat=True to permit multiple function calls")
    workload = FunctionWorkload(function, args, kwargs)
    return Profiler(
        workload, selected, on_error=on_error, include_environment=include_environment
    ).run()


def profile_function(function: Callable[P, R]) -> Callable[P, R]:
    """Print an instrumented latency and memory summary for each invocation.

    The wrapped function runs once. Its return value, exceptions and metadata
    are preserved. Timing includes the overhead of active memory monitoring.
    """
    if not callable(function):
        raise TypeError("function must be callable")
    measurement = MemoryMeasurement()

    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        started = completed = False
        value: R
        elapsed_ms = 0.0

        def invoke() -> None:
            nonlocal started, completed, value, elapsed_ms
            start = perf_counter_ns()
            started = True
            value = function(*args, **kwargs)
            completed = True
            elapsed_ms = (perf_counter_ns() - start) / 1_000_000

        workload = FunctionWorkload(invoke)
        name = getattr(function, "__qualname__", type(function).__name__)
        try:
            memory = measurement.measure(workload)
        except Exception as exc:
            if started and not completed:
                raise
            if not started:
                invoke()
            summary = f"{name}: memory unavailable ({type(exc).__name__})"
        else:
            summary = (
                f"{name}: {elapsed_ms:.6g} ms (includes memory instrumentation overhead), "
                f"Python peak {memory['python_peak_mib']:.6g} MiB, "
                f"sampled process RSS peak {memory['rss_peak_mib']:.6g} MiB"
            )
        try:
            print(summary)
        except (OSError, ValueError):
            # Terminal output is incidental to the callable's result.
            pass
        return value

    return wrapped


def profile_model(
    model: Any,
    X: Any,
    *,
    metrics: Sequence[str] = ("latency",),
    warmup: int = 1,
    repetitions: int = 1,
    batch_size: int = 1,
    include_environment: bool = False,
    on_error: ErrorPolicy = "raise",
) -> ProfileResult:
    """Profile an already-fitted estimator with a callable `predict` method.

    Parameters
    ----------
    model : object
        Fitted estimator.
    X : table
        Representative 2D data passed through in its original container type.
    metrics : sequence of str, default=("latency",)
        One or more measurement strategy names.
    warmup : int, default=1
        Unmeasured calls on the first row or batch before latency timing.
    repetitions : int, default=1
        Number of timed passes over X. Every memory strategy runs one pass.
    batch_size : int, default=1
        Rows per prediction call. The last batch may contain fewer rows.
    include_environment : bool, default=False
        Include host and library metadata.
    on_error : {"raise", "record"}, default="raise"
        Propagate errors or store them in the result.

    Returns
    -------
    ProfileResult
        Latency is per prediction call at the requested batch size.
    """
    workload = EstimatorWorkload(model, X, batch_size=batch_size)
    selected = _select_measurements(metrics, warmup, repetitions)
    return Profiler(
        workload, selected, on_error=on_error, include_environment=include_environment
    ).run()


def profile(
    model: Any,
    X: Any,
    *,
    measurements: Sequence[BaseMeasurement] | None = None,
    on_error: ErrorPolicy = "raise",
    include_environment: bool = False,
) -> ProfileResult:
    """Profile a fitted estimator using latency alone or explicit strategies."""
    workload = EstimatorWorkload(model, X)
    selected = [LatencyMeasurement()] if measurements is None else measurements
    return Profiler(
        workload, selected, on_error=on_error, include_environment=include_environment
    ).run()


class RepeatedProfilingError(RuntimeError):
    """Report an unsuccessful repeated profile and expose all attempted runs."""

    def __init__(self, result: RepeatedProfileResult) -> None:
        self.result = result
        first = result.failed_runs[0]
        error = next(iter(first.result.errors.values()))
        super().__init__(
            f"{len(result.failed_runs)} profiling run(s) failed. "
            f"Run {first.repetition_index}: {error['exception_type']}: {error['message']}"
        )


def _aggregate(runs: list[RepeatedRunResult]) -> dict[str, AggregateMetricStatistics]:
    """Aggregate finite metrics across successful runs."""
    observations: dict[str, list[float]] = {}
    for run in runs:
        if run.status != "completed":
            continue
        for strategy, metrics in run.result.measurements.items():
            for key, value in metrics.items():
                if type(value) in (int, float) and math.isfinite(value):
                    observations.setdefault(f"{strategy}.{key}", []).append(
                        float(value)
                    )

    summary = {}
    for key, values in observations.items():
        values.sort()
        mean = fmean(values)
        deviation = stdev(values) if len(values) > 1 else 0.0
        summary[key] = AggregateMetricStatistics(
            n=len(values),
            mean=mean,
            median=median(values),
            std_dev=deviation,
            minimum=values[0],
            maximum=values[-1],
            coefficient_of_variation=deviation / abs(mean) * 100 if mean else None,
            p05=percentile(values, 0.05),
            p95=percentile(values, 0.95),
        )
    return summary


def profile_repeated(
    model: Any,
    X: Any,
    *,
    repetitions: int = 1,
    measurements: Sequence[BaseMeasurement] | None = None,
    isolate_process: bool = False,
    worker_timeout_s: float | None = None,
    on_error: ErrorPolicy = "raise",
    include_environment: bool = False,
    experiment_name: str | None = None,
) -> RepeatedProfileResult:
    """Repeat complete single-row profiles in the current process.

    Each run includes the selected strategies' own warmups and passes.
    The optional experiment name labels the exported result. After all runs,
    the raising policy reports failures with a `RepeatedProfilingError`.
    Isolation and worker timeouts require an external runner.
    """
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    if isolate_process or worker_timeout_s is not None:
        raise ValueError(
            "Use an external runner for process isolation or worker timeouts"
        )
    if on_error not in ("raise", "record"):
        raise ValueError("on_error must be 'raise' or 'record'")
    if experiment_name is not None and (
        not isinstance(experiment_name, str) or not experiment_name.strip()
    ):
        raise ValueError("experiment_name must be a non-empty string or None")

    workload = EstimatorWorkload(model, X)
    selected = [LatencyMeasurement()] if measurements is None else measurements
    profiler = Profiler(
        workload, selected, on_error="record", include_environment=include_environment
    )
    runs = []
    for index in range(1, repetitions + 1):
        result = profiler.run()
        status = "failed" if result.errors else "completed"
        runs.append(RepeatedRunResult(index, status, result))

    repeated = RepeatedProfileResult(
        experiment_name,
        repetitions,
        tuple(runs),
        _aggregate(runs),
        runs[0].result.environment,
    )
    if repeated.failed_runs and on_error == "raise":
        raise RepeatedProfilingError(repeated)
    return repeated
