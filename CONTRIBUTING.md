# Contributing to ModelDiet

Create and activate a local environment using Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,dev,ml]'
python -c 'import modeldiet; print(modeldiet.__file__)'
```

The output should point to this checkout's `src/modeldiet/__init__.py`. The
`ml` extra enables the fitted-model integration tests and examples.

```bash
python -m pytest -v
python -m pytest -m integration -v
python -m pytest --cov=modeldiet --cov-report=term-missing
ruff check .
ruff format --check .
mypy
```

Coverage combines lines and branches and must reach at least 80%. Keep
measurement tests deterministic. Use a fake clock for timing arithmetic and
a synchronization event for RSS sampling. Put real estimator, CLI and export
workflows in the integration suite. New strategy docstrings should describe
their units, how many times they invoke the workload, and the limits of the
measurement. See the [architecture](docs/architecture.md) and
[learning guide](docs/learning_guide.md) for where to put changes.
