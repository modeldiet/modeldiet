
from __future__ import annotations

import json

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from modeldiet.profiling.trace.events import TraceEvent
from modeldiet.profiling.trace.call_tree import CallTree
from modeldiet.profiling.trace.metrics import (
    TraceMetrics,
    FunctionMetrics,
)
from modeldiet.profiling.trace.exporters import TraceExporter


class TraceResult:
    """Represents the completed result of a profiling session.

    Combines execution events, the reconstructed call tree,
    and aggregated performance metrics.
    """

    def __init__(
        self,
        events: list[TraceEvent],
    ) -> None:
        self.events = list(events)

        # Reconstruct execution hierarchy.
        self.call_tree = CallTree(self.events)

        # Calculate performance metrics.
        self.metrics = TraceMetrics(self.call_tree)

        # Store result metadata.
        self.created_at = datetime.now(timezone.utc)

    # Tree access
    

    def print_tree(self) -> None:
        """Print the execution hierarchy."""

        print("\nExecution Trace\n")
        self.call_tree.print_tree()

    def get_call_tree(self) -> CallTree:
        """Return the reconstructed call tree."""

        return self.call_tree

    # Metrics access

    def print_summary(self) -> None:
        """Print aggregated execution statistics."""

        self.metrics.print_summary()

    def get_function_metrics(
        self,
        function_name: str,
    ) -> FunctionMetrics | None:
        """Get aggregated metrics for a function."""

        return self.metrics.get_function_metrics(function_name)

    def get_slowest_functions(
        self,
        limit: int = 10,
    ) -> list[FunctionMetrics]:
        """Return functions ordered by inclusive execution time."""

        return self.metrics.get_slowest_functions(limit)

    def get_bottlenecks(
        self,
        limit: int = 10,
    ) -> list[FunctionMetrics]:
        """Return functions ordered by exclusive execution time."""

        return self.metrics.get_bottlenecks(limit)

    # Result metadata

    @property
    def total_calls(self) -> int:
        return self.metrics.get_total_calls()

    @property
    def unique_functions(self) -> int:
        return self.metrics.get_unique_functions()

    @property
    def total_execution_time(self) -> float:
        """Return total root execution duration in seconds."""

        return self.metrics.get_total_execution_time()

    # Serialization

    def to_dict(self) -> dict[str, Any]:
        """Convert the complete profiling result to a dictionary."""

        return {
            "schema_version": "1.0",
            "created_at": self.created_at.isoformat(),
            "summary": {
                "total_execution_time": self.total_execution_time,
                "total_calls": self.total_calls,
                "unique_functions": self.unique_functions,
            },
            "events": [
                {
                    "event_id": event.event_id,
                    "parent_id": event.parent_id,
                    "event_type": event.event_type,
                    "name": event.name,
                    "filename": event.filename,
                    "lineno": event.lineno,
                    "module": event.module,
                    "start_time": event.start_time,
                    "end_time": event.end_time,
                    "duration": event.duration,
                    "thread_id": event.thread_id,
                }
                for event in self.events
            ],
            "metrics": self.metrics.to_dict(),
        }

    def to_json(
        self,
        path: str | Path | None = None,
        indent: int = 4,
    ) -> str:
        """Serialize the profiling result to JSON.

        If a path is provided, the JSON is also written to disk.

        Returns:
            Serialized JSON string.
        """

        data = self.to_dict()

        json_data = json.dumps(
            data,
            indent=indent,
            default=str,
        )

        if path is not None:
            output_path = Path(path)

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_path.write_text(
                json_data,
                encoding="utf-8",
            )

        return json_data

    def export(
    self,
    path: str | Path,
    format: str | None = None,
    ) -> None:
        """Export profiling results."""

        TraceExporter.export(
            result=self,
            path=path,
            format=format,
        )

    def __repr__(self) -> str:
        return (
            f"TraceResult("
            f"total_calls={self.total_calls}, "
            f"unique_functions={self.unique_functions}, "
            f"total_execution_time="
            f"{self.total_execution_time:.6f}s)"
        )
