# Python API and result schema

| Entry point | Common use |
| --- | --- |
| `profile_function(function)` | Decorate a synchronous function and print an instrumented summary per invocation. |
| `profile_callable(function, args=(), kwargs=None, ...)` | Return a direct function profile. Set `allow_repeat=True` to permit extra calls. |
| `profile_model(model, X, ...)` | Profile a fitted object with `predict(X)`, optionally in batches. |
| `profile(model, X, measurements=None, ...)` | Retain latency-only, single-row profiling and accept workload-based strategy objects. |
| `profile_repeated(model, X, repetitions=1, ...)` | Retain separate in-process runs and aggregate their successful metrics. |

The direct function and model APIs accept `metrics`, `warmup`,
`repetitions`, `include_environment` and `on_error`. Only latency uses the
warmup and repetitions values. The available metric names are `latency`,
`memory`, `python_traced_allocation` and `process_rss`. The default
`on_error="raise"` propagates strategy or workload exceptions. With
`on_error="record"`, a failed strategy is omitted from `measurements`,
and its exception type and message appear in `errors`. Other strategies
still run. Argument validation errors always raise.

## Single profile schema 2

| Key | Value |
| --- | --- |
| `schema_version` | Integer `2`. |
| `workload_name` | Callable name or model class name. |
| `workload_type` | `function`, `estimator`, or `custom`. |
| `measurements` | Strategy names mapped to dictionaries of metric keys and values. |
| `configuration` | Execution mode and strategy settings. Estimator profiles also include model module, input type, sample and feature counts, and batch size. |
| `environment` | Object or null. |
| `errors` | Names mapped to objects with `exception_type` and `message`. |

`result.latency` and `result.memory` provide convenient access to available
built-in metrics. Use `result.measurements` to see each strategy independently.
Read [Measurements](measurements.md) for each key's unit and meaning.
Absent measurements stay absent, and non-finite values export as JSON null.
The terminal and Markdown summaries identify unavailable values as such.
Use `to_dict()` for a detached JSON-compatible mapping and `to_json(path)`
for the complete record. `to_markdown(path)` writes a human-readable summary.
Use `ProfileResult.from_dict(mapping)` or `ProfileResult.from_json(path)` to
load saved single-profile data.

## Repeated profiles

Repeated JSON has `schema_version: 2` and
`result_type: "modeldiet.repeated_profile"`. Each item in `runs` records its
one-based index, status and nested single profile. Aggregates in `summary` use
keys like `latency.mean_ms` and describe finite values from completed runs.
`std_dev` is sample standard deviation, zero for one observation.
`coefficient_of_variation` is a percentage, or null for zero mean.
Use `RepeatedProfileResult.to_json` or `to_markdown` to export and
`RepeatedProfileResult.from_json` to load a repeated JSON file. Consumers
can use `ProfileResult.from_dict` on individual nested profiles. The raising policy attempts
each requested run and then raises `RepeatedProfilingError` with all attempts
available on `exc.result`.
