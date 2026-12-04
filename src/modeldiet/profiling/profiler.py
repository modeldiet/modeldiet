"""Run selected measurements and assemble a profile result."""

from collections.abc import Sequence
from typing import Any, Literal

from modeldiet.profiling.base import BaseMeasurement
from modeldiet.profiling.environment import collect_environment
from modeldiet.result import ProfileResult
from modeldiet.workloads import BaseWorkload, EstimatorWorkload, FunctionWorkload


class Profiler:
    """Coordinate independent strategies for an executable workload.

    Parameters
    ----------
    workload : BaseWorkload
        Workload to execute.
    measurements : sequence of BaseMeasurement
        Named measurement strategies to apply in the supplied order.
    on_error : {"raise", "record"}, default="raise"
        Propagate errors or record them and continue.
    include_environment : bool, default=False
        Include optional host and library metadata.
    """

    def __init__(
        self,
        workload: BaseWorkload,
        measurements: Sequence[BaseMeasurement],
        *,
        on_error: Literal["raise", "record"] = "raise",
        include_environment: bool = False,
    ) -> None:
        if on_error not in ("raise", "record"):
            raise ValueError("on_error must be 'raise' or 'record'")
        if not isinstance(workload, BaseWorkload):
            raise TypeError("workload must be a BaseWorkload instance")
        selected = tuple(measurements)
        if not selected:
            raise ValueError("measurements must contain at least one measurement")
        if any(not isinstance(item, BaseMeasurement) for item in selected):
            raise TypeError("each measurement must be a BaseMeasurement instance")
        names = [getattr(item, "name", type(item).__name__) for item in selected]
        if len(set(names)) != len(names) or "environment" in names:
            raise ValueError(
                "measurement names must be unique and exclude 'environment'"
            )

        self.workload = workload
        self.measurements = dict(zip(names, selected, strict=True))
        self.on_error = on_error
        self.include_environment = include_environment

    def run(self) -> ProfileResult:
        """Execute strategies and return the measured values and configuration."""
        values = {}
        errors = {}
        settings = {}

        for name, measurement in self.measurements.items():
            try:
                settings[name] = measurement.configuration()
                values[name] = measurement.measure(self.workload)
            except Exception as exc:
                if self.on_error == "raise":
                    raise
                errors[name] = {
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }

        environment = None
        if self.include_environment:
            try:
                environment = collect_environment()
            except Exception as exc:
                if self.on_error == "raise":
                    raise
                errors["environment"] = {
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }

        name = getattr(self.workload, "name", type(self.workload).__name__)
        workload_type = "custom"
        configuration: dict[str, Any] = {
            "measurements": settings,
            "include_environment": self.include_environment,
            "on_error": self.on_error,
        }
        if isinstance(self.workload, FunctionWorkload):
            workload_type = "function"
            configuration["execution_mode"] = "function_invocation"
        elif isinstance(self.workload, EstimatorWorkload):
            workload_type = "estimator"
            configuration.update(
                model_module=self.workload.model_module,
                input_type=type(self.workload.X).__name__,
                sample_count=self.workload.sample_count,
                feature_count=self.workload.feature_count,
                batch_size=self.workload.batch_size,
                execution_mode=(
                    "single_sample" if self.workload.batch_size == 1 else "batch_call"
                ),
            )

        return ProfileResult(
            name, workload_type, values, configuration, environment, errors
        )
