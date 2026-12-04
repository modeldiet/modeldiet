# Architecture

The public API turns a callable or fitted estimator into a workload. The
profiler runs one or more measurement strategies and returns a result. The CLI
loads a user-supplied Python script and uses the same public API.

```text
Python API or CLI
        |
        v
BaseWorkload <--- Profiler ---> BaseMeasurement
                      |
                      v
                ProfileResult
```

- A workload exposes individual invocations. Function workloads bind arguments.
  Estimator workloads choose row or batch slices while keeping the input type.
- A measurement controls its clock, warmups, passes, and sampling. The profiler
  handles strategy selection, errors, and optional environment metadata.
- The result owns export and load methods. Consumers can depend on the schema
  described in [API](api.md) without using the profiling engine.
- An adapter for a future workload can implement `BaseWorkload`. A future
  measurement can implement `BaseMeasurement`. The existing profiler can receive
  either directly. Framework synchronization and device measurement belong
  in their corresponding adapter or strategy.

The decorator uses the same memory strategy as the direct API, with a timer
inside its single monitored invocation. Its terminal summary labels this
instrumented duration.
