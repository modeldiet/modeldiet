# Rebuild ModelDiet one file at a time

Make each step work in a small example before moving on. In this tree, package
initializers already import later steps. During a manual rebuild you can keep
those initializers empty until you implement their dependencies.

| Order and source file | What it does and who uses it | Python concepts and tests |
| --- | --- | --- |
| 1. `workloads/base.py` | Defines `BaseWorkload.execute()` and the default one-call iterator. Workload implementations and every strategy share this interface. | Abstract base classes, bound methods, iterators. Start with `test_function.py` and the custom workload in `test_api.py`. |
| 2. `workloads/function.py` | `FunctionWorkload` binds function arguments. The direct API and decorator use it. | Callable objects, tuple and dict copies, `*args` and `**kwargs`. Use `test_function.py`. |
| 3. `workloads/estimator.py` | `EstimatorWorkload` validates shape and binds one prediction call per slice. The model APIs use it. | Duck typing, slicing, pandas positional indexing and `partial`. Use `test_estimator.py`. |
| 4. `workloads/__init__.py` | Re-exports workload classes for the API, profiler and contributors. | Package imports and `__all__`. The workload and API tests import through it. |
| 5. `profiling/base.py` | `BaseMeasurement` provides the strategy contract and customizable configuration. The profiler accepts any implementation. | Abstract methods and composition. Use the custom strategy in `test_api.py`. |
| 6. `profiling/latency.py` | `LatencyMeasurement` warms up, times calls and computes percentiles. The API selects it and repeats can use its percentile helper. | Monotonic clocks, unit conversion and interpolation. Use the fake clock in `test_latency.py`. |
| 7. `profiling/memory.py` | `MemoryMeasurement` owns tracing and sampler resources. The two specialized classes select one instrument each. The decorator also uses this code. | Context managers, `ExitStack`, threads, events and locks. Use `test_memory.py` and `test_function.py`. |
| 8. `profiling/environment.py` | `collect_environment()` reads optional context for the profiler. | OS metadata and distribution discovery. Use the environment tests in `test_api.py`. |
| 9. `result.py` | `ProfileResult` provides summaries, export and loading. The repeated records hold run status and aggregates. The profiler, API and CLI depend on it. | Dataclasses, JSON, file paths and class methods. Use `test_result.py` and the repeated tests in `test_api.py`. |
| 10. `profiling/profiler.py` | `Profiler` runs the selected strategies, records or raises errors, and attaches configuration. The direct APIs delegate to it. | Composition, exception handling and dictionary assembly. Use `test_api.py`. |
| 11. `profiling/__init__.py` | Gives the API and strategy authors a stable import path for profiling classes. | Re-exports. The measurement tests import these classes. |
| 12. `api.py` | Provides the public wrappers and the decorator. It also coordinates repeated runs and their statistics. | Function composition, `wraps`, type parameters and aggregation. Use `test_api.py` and `test_function.py`. |
| 13. `__init__.py` | Exposes the public entry points and result classes from the package root. | Package public API and `__all__`. Use the import tests in `test_api.py`. |
| 14. `cli.py` | Reads terminal arguments, imports the local script, calls the Python API, and exports a result. | argparse, JSON, importlib, context managers and exit codes. Use `test_cli.py` and the installed-command integration test. |

For a latency profile, follow `profile_model` into `EstimatorWorkload`, then
`Profiler.run()`, then `LatencyMeasurement.measure()`. The workload yields a
bound `predict` call for each slice. The strategy times a call and returns
plain numbers. The profiler builds a `ProfileResult`, whose export methods
write those numbers and their configuration.

For the decorator, follow `profile_function` into its wrapper. The wrapper
binds a single invocation. `MemoryMeasurement` installs and then cleans up
instrumentation. The invocation records its instrumented duration and saves
the function's return value. An ordinary caller receives that same value.
