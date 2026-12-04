# ModelDiet

ModelDiet measures execution latency and memory for Python callables and fitted
estimators. It reports call timings, Python-traced allocations, and changes in
resident process memory.

ModelDiet requires Python 3.11 or newer. From a checkout, install it with
`python -m pip install -e .`. Install `.[ml]` to run the pandas and scikit-learn
examples.

- [Profile a Python function](function_profiling.md).
- [Profile predictions from a fitted estimator](model_profiling.md).
- [Run a profile from the command line](cli.md).
- [Interpret measurements and their units](measurements.md).
