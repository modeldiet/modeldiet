# Model profiling

Pass a model you've already fitted and representative inputs in the form its
`predict(X)` method accepts.

```python
from modeldiet import profile_model

result = profile_model(model, X_test)
result.summary()
```

Common inputs are NumPy arrays, pandas DataFrames and nested lists or tuples.
ModelDiet keeps the container type and uses positional rows for DataFrames.
It checks the prediction interface and input shape. Any fitted-state checks
run in the estimator's own `predict` method.

```python
result = profile_model(
    model,
    X_test,
    metrics=["latency", "memory"],
    warmup=5,
    repetitions=10,
    batch_size=32,
    include_environment=True,
)
```

The default batch size of one measures one prediction call for each row.
Larger batches measure call latency for slices, including a shorter final
batch when needed. The result labels the mode and records the requested batch
size. Calls from both full and partial batches may contribute to the same
latency distribution. Warmups run on the first slice before the latency passes.
Each repetition is a full pass over the given rows. Memory has its own single
pass with the same grouping. The latencies are pooled across all timed passes.

Use `profile_repeated(model, X_test, repetitions=3)` to retain three complete
in-process profiles and numeric aggregates across successful runs. Choose
workload data with stable shape and predictions that can be repeated safely.
