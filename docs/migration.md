# Migrating from the original ModelDiet

| Original implementation | Refactored core |
| --- | --- |
| `api.profile`, `profiling.orchestrator` | `api.profile` preserves the latency-only default, first-row warmup, one call per row, and raise/record policy. `profiling.profiler` coordinates workload-based strategies. |
| `profiling.measurements` input validation and row slicing | `workloads.estimator` validates the prediction interface and preserves the input container. |
| `profiling.measurements.LatencyMeasurement` | `profiling.latency` uses a nanosecond clock and standard-library statistics with the same linear percentile interpolation. |
| `profiling.batch.BatchInferenceMeasurement` | Choose `batch_size` in `profile_model` and call again for each size you want to study. Batch latency and the partial final batch are retained. Throughput and multi-size aggregate reports belong in a benchmark consumer. |
| Traced allocation, endpoint RSS and peak RSS | `profiling.memory` provides independently selectable traced allocation and RSS strategies. The latter records both endpoints and a sampled peak. The combined memory metric uses one pass. |
| `profiling.environment` | Optional metadata using distribution metadata, including for NumPy. Environment key names and the RAM unit are documented in [measurements](measurements.md). |
| `profiling.repeated`, worker and isolation runner | `profile_repeated` runs complete profiles in process and retains attempted results. Spawn isolation and worker timeouts belong in an external runner. |
| `result.py` schema 1 | Schema 2 uses workload metadata, named dictionaries of plain values under `measurements`, and separate configuration and errors. |
| Model wrappers, driver, pickle sizing, benchmark runner and model training | Outside the profiling core. Applications provide already-fitted estimators. |
| Plotly, HTML, desktop, visualization CLI and demo | Outside this core. The `modeldiet` command now profiles local scripts. |

## Compatibility details

`profile(model, X, measurements=..., on_error=..., include_environment=...)`
keeps its calling convention. Port custom strategy implementations from
`measure(model, X)` to `measure(workload)`. Import `BaseMeasurement` from
`modeldiet.profiling`. Strategy results are plain metric mappings. Read
`result.latency` or `result.measurements["latency"]` in place of
`result.measurements["latency"].metrics`. The measured call count is now
`execution_count`; input row count is available as `configuration["sample_count"]`.

Use `profile_repeated(..., isolate_process=False)` for in-process repetitions.
In-process execution is the new default. Requests for isolation or explicit
worker timeouts raise an actionable error. Use `profile_model(..., repetitions=n)`
for pooled latency across passes over the input. Use `profile_repeated` for
per-run records and statistics. A failed run under the raising policy still
produces a `RepeatedProfilingError` carrying the attempted profiles.

For archived schema-1 reports, use the original reader. To migrate a single
record, map `model_class` to `workload_name` and set `workload_type` to
`"estimator"`. Unwrap each old metric's `value`, carry measurement errors into
`errors`, and use the documented schema-2 metric names and units. Schema 2
readers reject schema 1 so a data consumer can dispatch by version. Benchmark
and visualization projects can consume schema-2 JSON, group by workload and
configuration, and display the metrics with the units in the schema reference.

## Test selectors when adopting the refactor

Use `pytest -m integration` for fitted-estimator, export and CLI workflows.
Replace visualization-specific import smoke tests with a core-only import
and `modeldiet --help`. Point legacy measurement, public API and repeated
profile jobs at the new files under `tests/`. Keep the 80% line and branch
coverage gate. Benchmark, visualization and isolated-worker selectors belong
with the components they test.
