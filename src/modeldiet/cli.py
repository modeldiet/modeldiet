"""Profile a callable or estimator factory from a trusted local Python script."""

import argparse
import importlib.util
import json
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from modeldiet.api import METRICS, profile_callable, profile_model


def _invalid_constant(value: str) -> None:
    raise ValueError(f"{value} is not a JSON value")


def _json_argument(raw: str, expected: type, option: str) -> Any:
    try:
        value = json.loads(raw, parse_constant=_invalid_constant)
    except ValueError as exc:
        raise ValueError(f"{option} requires valid JSON: {exc}") from exc
    if not isinstance(value, expected):
        raise ValueError(
            f"{option} must be a JSON {'array' if expected is list else 'object'}"
        )
    return value


@contextmanager
def _script_callable(path: Path, name: str) -> Iterator[Callable[..., Any]]:
    if not path.is_file() or path.suffix != ".py":
        raise ValueError(f"Expected an existing local .py file: {path}")
    if not name.isidentifier():
        raise ValueError(f"Invalid Python callable name: {name!r}")

    module_name = f"_modeldiet_script_{uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not import Python script: {path}")
    module = importlib.util.module_from_spec(spec)
    original_path = sys.path[:]
    sys.path.insert(0, str(path.parent))
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        function = getattr(module, name, None)
        if not callable(function):
            raise ValueError(f"{name!r} is missing or not callable in {path.name}")
        yield function
    finally:
        sys.modules.pop(module_name, None)
        sys.path[:] = original_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modeldiet",
        description="Measure execution latency and memory for Python workloads.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    profile = commands.add_parser(
        "profile", help="Profile a trusted local Python script"
    )
    workloads = profile.add_subparsers(dest="workload", required=True)
    function = workloads.add_parser("function", help="Profile a callable")
    function.add_argument(
        "--args", default="[]", help="Positional arguments as a JSON array"
    )
    function.add_argument(
        "--kwargs", default="{}", help="Keyword arguments as a JSON object"
    )
    function.add_argument(
        "--allow-repeat", action="store_true", help="Permit extra calls"
    )
    model = workloads.add_parser("model", help="Profile a factory returning (model, X)")
    model.add_argument(
        "--batch-size", default=1, type=int, help="Rows per prediction call"
    )
    for command, warmup in ((function, 0), (model, 1)):
        command.add_argument(
            "script", type=Path, help="Trusted script; importing runs its code"
        )
        command.add_argument("name", help="Top-level callable name")
        command.add_argument(
            "--metrics", nargs="+", choices=METRICS, default=["latency"]
        )
        command.add_argument(
            "--warmup", type=int, default=warmup, help="Unmeasured latency calls"
        )
        command.add_argument(
            "--repetitions", type=int, default=1, help="Measured latency passes"
        )
        command.add_argument("--include-environment", action="store_true")
        command.add_argument("--export", type=Path, help="Path for a JSON result")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, print a profile and optionally export it."""
    options = _parser().parse_args(argv)
    try:
        if options.workload == "function":
            args = _json_argument(options.args, list, "--args")
            kwargs = _json_argument(options.kwargs, dict, "--kwargs")
        with _script_callable(options.script.resolve(), options.name) as target:
            settings = {
                "metrics": options.metrics,
                "warmup": options.warmup,
                "repetitions": options.repetitions,
                "include_environment": options.include_environment,
            }
            if options.workload == "function":
                result = profile_callable(
                    target, args, kwargs, allow_repeat=options.allow_repeat, **settings
                )
            else:
                workload = target()
                if not isinstance(workload, tuple) or len(workload) != 2:
                    raise ValueError(
                        "Model factory must return a tuple (fitted estimator, X)"
                    )
                model, X = workload
                result = profile_model(
                    model, X, batch_size=options.batch_size, **settings
                )

        if options.export is not None:
            result.to_json(options.export)
        result.summary()
    except (Exception, SystemExit) as exc:
        print(f"modeldiet: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
