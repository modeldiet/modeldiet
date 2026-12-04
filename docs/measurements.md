# Measurements and units

## Latency

| Field | Unit | Meaning |
| --- | --- | --- |
| `mean_ms` | ms | Arithmetic mean of measured calls. |
| `p50_ms` | ms | Median of measured calls. |
| `p90_ms`, `p95_ms`, `p99_ms` | ms | Linear interpolation at index `(n - 1) × percentile_fraction` in the sorted times. |
| `execution_count` | count | Total measured calls across passes. Warmups are excluded. |

Dedicated timing uses `time.perf_counter_ns()` and divides by one million.
Estimator slices are created outside the timed interval. Timer overhead,
Python dispatch, the workload itself, and disposing of temporary return values
can influence very short call times. A single observation gives the same value
at every percentile. With a few observations, a tail percentile depends heavily
on the slowest calls. CPU scheduling, background work, model state, caches,
and ambient process instrumentation can all affect the numbers.

The execution mode identifies a function invocation, single-sample prediction,
or batch prediction call. Batch latency describes one call across at most the
configured number of rows. The decorator's duration includes active memory
monitoring. Dedicated measurement leaves the caller's existing tracing state
alone.

## Memory

| Field | Unit | Meaning |
| --- | --- | --- |
| `python_peak_mib` | MiB | Process-wide peak bytes observed by `tracemalloc` during one profiling pass. |
| `rss_before_mib` | MiB | Whole-process resident set size before the pass and sampler start. |
| `rss_after_mib` | MiB | Whole-process RSS endpoint after the invocations. |
| `rss_delta_mib` | MiB | After minus before. The value may be negative. |
| `rss_peak_mib` | MiB | Maximum of the endpoints and values observed by the sampling thread. |
| `rss_peak_increase_mib` | MiB | Observed peak minus the initial RSS. |

One MiB is `1024**2` bytes. Python tracing covers allocations visible to
`tracemalloc`, including some extension allocations when registered with
Python's tracer. Native allocations outside the trace may still affect RSS.
Other work in the same process, allocator retention and the instrumentation
itself can affect both sets of readings. A periodic RSS sampler can miss
short-lived spikes, particularly if Python code holds the GIL. Existing
`tracemalloc` sessions are left intact and the dedicated traced measurement
reports a conflict. Run memory profiles in separate processes when isolation
from other workload activity is essential.

Select `"python_traced_allocation"` for tracing alone and `"process_rss"`
for endpoint and peak RSS alone. Select `"memory"` for both in one pass,
where tracing overhead may affect RSS. In the strategy API, set
`sampling_interval_ms` to choose the requested polling interval. The default
is five milliseconds and actual sample intervals depend on scheduling.

## Environment metadata

When requested, the result includes Python and OS versions, machine
architecture, physical and logical CPU counts, total system RAM in GiB,
installed versions for ModelDiet, psutil, NumPy, pandas, scikit-learn and
XGBoost, and the values of common thread environment variables. Available
library versions are collected from installed distribution metadata. Unknown
or unavailable values appear as null in JSON.
