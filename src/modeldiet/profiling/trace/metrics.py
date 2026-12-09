
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modeldiet.profiling.trace.call_tree import (
        CallNode,
        CallTree,
    )


@dataclass
class FunctionMetrics:
    """Aggregated metrics for a function across invocations."""

    function_name: str

    call_count: int = 0

    total_inclusive_time: float = 0.0
    total_exclusive_time: float = 0.0

    min_duration: float | None = None
    max_duration: float | None = None

    @property
    def average_duration(self) -> float:
        """Average inclusive duration per invocation."""

        if self.call_count == 0:
            return 0.0

        return self.total_inclusive_time / self.call_count

    @property
    def average_exclusive_duration(self) -> float:
        """Average exclusive duration per invocation."""

        if self.call_count == 0:
            return 0.0

        return self.total_exclusive_time / self.call_count

    @property
    def inclusive_time(self) -> float:
        """Alias for total inclusive time."""

        return self.total_inclusive_time

    @property
    def exclusive_time(self) -> float:
        """Alias for total exclusive time."""

        return self.total_exclusive_time


class TraceMetrics:
    """Calculate performance metrics from a CallTree."""

    def __init__(self, call_tree: CallTree) -> None:
        self.call_tree = call_tree

        self.function_metrics: dict[str, FunctionMetrics] = {}

        self._calculate()

    def _calculate(self) -> None:
        """Calculate aggregated metrics for all recorded invocations."""

        metrics: dict[str, FunctionMetrics] = {}

        for node in self.call_tree.walk():
            name = node.name

            if name not in metrics:
                metrics[name] = FunctionMetrics(
                    function_name=name
                )

            metric = metrics[name]

            duration = node.duration
            exclusive_duration = node.exclusive_duration

            # Ignore incomplete invocations for duration statistics.
            # Their call counts are still retained.
            metric.call_count += 1

            if duration is None:
                continue

            metric.total_inclusive_time += duration

            if exclusive_duration is not None:
                metric.total_exclusive_time += exclusive_duration

            if metric.min_duration is None:
                metric.min_duration = duration
            else:
                metric.min_duration = min(
                    metric.min_duration,
                    duration
                )

            if metric.max_duration is None:
                metric.max_duration = duration
            else:
                metric.max_duration = max(
                    metric.max_duration,
                    duration
                )

        self.function_metrics = metrics

    def get_function_metrics(
        self,
        function_name: str
    ) -> FunctionMetrics | None:
        """Get aggregated metrics for a function."""

        return self.function_metrics.get(function_name)

    def get_total_calls(self) -> int:
        """Return total function invocations."""

        return self.call_tree.get_total_calls()

    def get_unique_functions(self) -> int:
        """Return number of unique function names."""

        return len(self.function_metrics)

    def get_total_execution_time(self) -> float:
        """Return total duration of root executions."""

        total = 0.0

        for root in self.call_tree.get_roots():
            if root.duration is not None:
                total += root.duration

        return total

    def get_function_statistics(self) -> dict[str, FunctionMetrics]:
        """Return metrics for all recorded functions."""

        return self.function_metrics

    def get_slowest_functions(
        self,
        limit: int = 10
    ) -> list[FunctionMetrics]:
        """Return functions ordered by total inclusive execution time."""

        if limit < 0:
            raise ValueError("limit must be non-negative")

        return sorted(
            self.function_metrics.values(),
            key=lambda metric: metric.total_inclusive_time,
            reverse=True
        )[:limit]

    def get_bottlenecks(
        self,
        limit: int = 10
    ) -> list[FunctionMetrics]:
        """Return functions ordered by total exclusive execution time."""

        if limit < 0:
            raise ValueError("limit must be non-negative")

        return sorted(
            self.function_metrics.values(),
            key=lambda metric: metric.total_exclusive_time,
            reverse=True
        )[:limit]

    def get_invocation_metrics(
        self,
        node: CallNode
    ) -> dict[str, float | None]:
        """Return metrics for an individual invocation."""

        return {
            "inclusive_time": node.duration,
            "exclusive_time": node.exclusive_duration,
        }

    def to_dict(self) -> dict:
        """Convert aggregated metrics into a serializable dictionary."""

        return {
            name: {
                "call_count": metric.call_count,
                "total_inclusive_time": metric.total_inclusive_time,
                "total_exclusive_time": metric.total_exclusive_time,
                "average_duration": metric.average_duration,
                "average_exclusive_duration": (
                    metric.average_exclusive_duration
                ),
                "min_duration": metric.min_duration,
                "max_duration": metric.max_duration,
            }
            for name, metric in self.function_metrics.items()
        }

    def print_summary(self) -> None:
        """Print a summary of execution metrics."""

        print("\nTrace Metrics")
        print("-" * 65)

        print(
            f"Total execution time: "
            f"{self.get_total_execution_time() * 1000:.3f} ms"
        )

        print(f"Total function calls: {self.get_total_calls()}")
        print(f"Unique functions: {self.get_unique_functions()}")

        print("\nFunction Statistics")
        print("-" * 65)

        header = (
            f"{'Function':<25}"
            f"{'Calls':>8}"
            f"{'Total (ms)':>12}"
            f"{'Avg (ms)':>12}"
        )

        print(header)
        print("-" * 65)

        for metric in self.get_slowest_functions():
            print(
                f"{metric.function_name:<25}"
                f"{metric.call_count:>8}"
                f"{metric.total_inclusive_time * 1000:>12.3f}"
                f"{metric.average_duration * 1000:>12.3f}"
            )
