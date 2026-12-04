"""Serializable profiling records and human-readable exports."""

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from html import escape
from pathlib import Path
from typing import Any, Self

SCHEMA_VERSION = 2


def _clean_json(value: Any) -> Any:
    """Convert non-finite floats to null and normalize nested containers."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _clean_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean_json(item) for item in value]
    return value


def _markdown(text: str) -> str:
    """Render one line of data as text inside a Markdown list."""
    text = escape(text.replace("\n", " ").replace("\r", " "), quote=False)
    for character in "\\`*_[]|":
        text = text.replace(character, "\\" + character)
    return text


def _read_json(path: str | Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load profile from {path}: {exc}") from exc


@dataclass(frozen=True)
class ProfileResult:
    """Capture the measured values, configuration, and any recorded errors.

    Attributes
    ----------
    workload_name : str
        Display name of the callable or model class.
    workload_type : str
        Typically `function` or `estimator`.
    measurements : dict
        Strategy names mapped to metric dictionaries. Time suffixes use
        milliseconds and memory suffixes use mebibytes.
    configuration : dict
        Workload and measurement options for interpreting results.
    environment : dict or None
        Optional system and library metadata.
    errors : dict
        Strategy or environment names mapped to exception type and message.
    schema_version : int
        Format version for downstream tools.
    """

    workload_name: str
    workload_type: str
    measurements: dict[str, dict[str, Any]] = field(default_factory=dict)
    configuration: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] | None = None
    errors: dict[str, dict[str, str]] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    @property
    def latency(self) -> dict[str, Any] | None:
        """Return latency metrics when available."""
        return self.measurements.get("latency")

    @property
    def memory(self) -> dict[str, Any] | None:
        """Return available built-in memory metrics when present."""
        values: dict[str, Any] = {}
        for strategy in ("memory", "python_traced_allocation", "process_rss"):
            values.update(self.measurements.get(strategy, {}))
        return values or None

    def _lines(self) -> list[str]:
        lines = [f"{self.workload_name} ({self.workload_type})"]
        mode = self.configuration.get("execution_mode")
        if mode is not None:
            lines.append(f"Execution mode: {mode}")
        for name, metrics in self.to_dict()["measurements"].items():
            parts = []
            for key, value in metrics.items():
                display = f"{value:.6g}" if isinstance(value, float) else str(value)
                parts.append(f"{key}={'unavailable' if value is None else display}")
            lines.append(f"{name}: {', '.join(parts)}")
        for name, details in self.errors.items():
            lines.append(f"{name}: {details['exception_type']}: {details['message']}")
        return lines

    def summary(self) -> None:
        """Print workload, available metrics, and recorded errors."""
        print("\n".join(self._lines()))

    def to_dict(self) -> dict[str, Any]:
        """Return a detached, JSON-compatible mapping."""
        return _clean_json(asdict(self))

    def to_json(self, path: str | Path) -> None:
        """Write a UTF-8 JSON result."""
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    def to_markdown(self, path: str | Path) -> None:
        """Write a Markdown summary of this result."""
        lines = ["# ModelDiet profile", "", f"- Schema version: {self.schema_version}"]
        lines.extend(f"- {_markdown(line)}" for line in self._lines())
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Self:
        """Load a schema-2 mapping and validate its record structure."""
        if not isinstance(payload, Mapping):
            raise ValueError("ProfileResult must be an object")
        version = payload.get("schema_version")
        if type(version) is not int or version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported ProfileResult schema version: {version!r}")
        for key in ("workload_name", "workload_type"):
            if not isinstance(payload.get(key), str) or not payload[key]:
                raise ValueError(f"{key} must be a non-empty string")

        measurements = payload.get("measurements", {})
        configuration = payload.get("configuration", {})
        environment = payload.get("environment")
        errors = payload.get("errors", {})
        for key, value in (
            ("measurements", measurements),
            ("configuration", configuration),
            ("errors", errors),
        ):
            if not isinstance(value, Mapping):
                raise ValueError(f"{key} must be an object")
        if environment is not None and not isinstance(environment, Mapping):
            raise ValueError("environment must be an object or null")
        for name, metrics in measurements.items():
            if not isinstance(metrics, Mapping):
                raise ValueError(f"Measurement {name!r} must be an object")
        for name, error in errors.items():
            if not isinstance(error, Mapping) or not all(
                isinstance(error.get(key), str) for key in ("exception_type", "message")
            ):
                raise ValueError(
                    f"Error {name!r} must give an exception_type and message"
                )

        return cls(
            workload_name=payload["workload_name"],
            workload_type=payload["workload_type"],
            measurements=_clean_json(measurements),
            configuration=_clean_json(configuration),
            environment=_clean_json(environment),
            errors=_clean_json(errors),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> Self:
        """Load a previously exported schema-2 result."""
        return cls.from_dict(_read_json(path))


@dataclass(frozen=True)
class AggregateMetricStatistics:
    """Statistics across finite per-run values of a single metric."""

    n: int
    mean: float
    median: float
    std_dev: float
    minimum: float
    maximum: float
    coefficient_of_variation: float | None
    p05: float
    p95: float


@dataclass(frozen=True)
class RepeatedRunResult:
    """One attempted run with its result and completion status."""

    repetition_index: int
    status: str
    result: ProfileResult


@dataclass(frozen=True)
class RepeatedProfileResult:
    """In-process repetition results and aggregates keyed by strategy and metric."""

    experiment_name: str | None
    repetitions_requested: int
    runs: tuple[RepeatedRunResult, ...]
    summary: dict[str, AggregateMetricStatistics]
    environment: dict[str, Any] | None = None
    schema_version: int = SCHEMA_VERSION
    result_type: str = "modeldiet.repeated_profile"

    @property
    def repetitions_attempted(self) -> int:
        """Return the number of attempted runs."""
        return len(self.runs)

    @property
    def repetitions_completed(self) -> int:
        """Return the number of successful runs."""
        return self.repetitions_attempted - len(self.failed_runs)

    @property
    def failed_runs(self) -> tuple[RepeatedRunResult, ...]:
        """Return the records with measurement errors."""
        return tuple(run for run in self.runs if run.status == "failed")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible mapping of runs and aggregates."""
        data = _clean_json(asdict(self))
        data["repetitions_completed"] = self.repetitions_completed
        return data

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Self:
        """Load a schema-2 repeated profile, including its single-profile runs."""
        if not isinstance(payload, Mapping):
            raise ValueError("RepeatedProfileResult must be an object")
        version = payload.get("schema_version")
        if type(version) is not int or version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported repeated profile schema version: {version!r}"
            )
        if payload.get("result_type") != "modeldiet.repeated_profile":
            raise ValueError("Unknown repeated profile result_type")

        requested = payload.get("repetitions_requested")
        raw_runs = payload.get("runs")
        raw_summary = payload.get("summary")
        if type(requested) is not int or requested < 1:
            raise ValueError("repetitions_requested must be a positive integer")
        if not isinstance(raw_runs, list) or len(raw_runs) > requested:
            raise ValueError("runs must be a list within the requested count")
        if not isinstance(raw_summary, Mapping):
            raise ValueError("summary must be an object")

        runs = []
        for index, raw_run in enumerate(raw_runs, start=1):
            if (
                not isinstance(raw_run, Mapping)
                or raw_run.get("repetition_index") != index
            ):
                raise ValueError(f"Invalid repeated run at index {index}")
            profile = raw_run.get("result")
            if not isinstance(profile, Mapping):
                raise ValueError(f"Invalid profile at index {index}")
            result = ProfileResult.from_dict(profile)
            status = "failed" if result.errors else "completed"
            if raw_run.get("status") != status:
                raise ValueError(f"Invalid run status at index {index}")
            runs.append(RepeatedRunResult(index, status, result))

        aggregates = {}
        for name, raw_metric in raw_summary.items():
            if not isinstance(raw_metric, Mapping):
                raise ValueError(f"Aggregate {name!r} must be an object")
            try:
                aggregates[name] = AggregateMetricStatistics(**_clean_json(raw_metric))
            except TypeError as exc:
                raise ValueError(f"Invalid aggregate {name!r}: {exc}") from exc

        experiment = payload.get("experiment_name")
        environment = payload.get("environment")
        if experiment is not None and not isinstance(experiment, str):
            raise ValueError("experiment_name must be a string or null")
        if environment is not None and not isinstance(environment, Mapping):
            raise ValueError("environment must be an object or null")
        return cls(
            experiment, requested, tuple(runs), aggregates, _clean_json(environment)
        )

    @classmethod
    def from_json(cls, path: str | Path) -> Self:
        """Load a previously exported schema-2 repeated result."""
        return cls.from_dict(_read_json(path))

    def to_json(self, path: str | Path) -> None:
        """Write repeated profile data as UTF-8 JSON."""
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    def to_markdown(self, path: str | Path) -> None:
        """Write a Markdown summary of the attempted runs and aggregates."""
        lines = [
            "# ModelDiet repeated profile",
            "",
            f"- Completed runs: {self.repetitions_completed}/{self.repetitions_requested}",
        ]
        for name, metric in self.summary.items():
            lines.append(f"- {_markdown(name)}: mean {metric.mean:.6g} (n={metric.n})")
        for run in self.failed_runs:
            lines.append(f"- Run {run.repetition_index} failed")
            for line in run.result._lines():
                lines.append(f"  - {_markdown(line)}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
