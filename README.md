# ModelDiet

ModelDiet measures latency and memory for ordinary Python callables and
already-fitted estimators. Use it to see how long calls take, how much memory
Python traces, and how resident memory changes for the whole process.
Benchmark datasets, model training, dashboards and hardware monitoring are
outside this core.

## Install the local package

Use Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Install `.[ml]` to run the pandas and scikit-learn examples.

## Profile a function

```python
from modeldiet import profile_callable, profile_function


def calculate(n):
    return sum(i**2 for i in range(n))


result = profile_callable(calculate, args=(10_000,))
result.summary()
result.to_json("results.json")
result.to_markdown("results.md")


@profile_function
def calculate_and_report(n):
    return calculate(n)


value = calculate_and_report(10_000)
```

The direct API times one call by default. The decorator runs the callable once
and prints latency measured with memory instrumentation active.

## Profile a fitted model

```python
from modeldiet import profile_model

result = profile_model(model, X_test)
result.summary()
```

The default warms up on the first row and times one prediction per row.
Use `batch_size=32` to time calls of up to 32 rows. To measure memory, pass
`metrics=["latency", "memory"]`. This adds a separate prediction pass.

## Use the terminal

```bash
modeldiet profile function examples/profile_function.py calculate --args '[10000]'
modeldiet profile model examples/profile_logistic_regression.py create_workload --export results.json
```

Supply only trusted local scripts. Importing a script executes its top-level
code. A model factory returns `(fitted_model, representative_inputs)`.

## Interpret the results

The timer and Python call overhead matter for short workloads. Tail
percentiles from a few calls are sensitive to individual samples.
Python-traced peaks cover allocations visible to `tracemalloc`. RSS includes
the entire process and a polling thread can miss short-lived peaks. See
[Measurements](docs/measurements.md) for details.

## Contribute

Install the development extras with `python -m pip install -e '.[test,dev,ml]'`.
See [CONTRIBUTING](CONTRIBUTING.md) for checks and the
[learning guide](docs/learning_guide.md) for a file-by-file reading order.
See [Migration](docs/migration.md) for differences from the original API.
