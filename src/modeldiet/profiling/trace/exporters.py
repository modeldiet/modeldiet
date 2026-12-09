
from __future__ import annotations

import csv
import json

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from modeldiet.profiling.trace.result import TraceResult


class BaseExporter(ABC):
    """Base class for trace exporters."""

    @abstractmethod
    def export(
        self,
        result: TraceResult,
        path: str | Path,
    ) -> None:
        """Export profiling results to a file."""
        raise NotImplementedError

    @staticmethod
    def _prepare_path(path: str | Path) -> Path:
        """Create parent directories if necessary."""

        output_path = Path(path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        return output_path


class JSONExporter(BaseExporter):
    """Export complete profiling results as JSON."""

    def __init__(self, indent: int = 4) -> None:
        self.indent = indent

    def export(
        self,
        result: TraceResult,
        path: str | Path,
    ) -> None:
        output_path = self._prepare_path(path)

        data = result.to_dict()

        output_path.write_text(
            json.dumps(
                data,
                indent=self.indent,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


class ChromeTraceExporter(BaseExporter):
    """Export execution events in Chrome Trace Event Format.

    Duration values are represented in microseconds.
    """

    def export(
        self,
        result: TraceResult,
        path: str | Path,
    ) -> None:
        output_path = self._prepare_path(path)

        trace_events: list[dict[str, Any]] = []

        for event in result.events:
            if event.end_time is None:
                continue

            trace_event = {
                "name": event.name,
                "cat": event.event_type,
                "ph": "X",
                "ts": event.start_time * 1_000_000,
                "dur": (
                    event.end_time - event.start_time
                ) * 1_000_000,
                "pid": 1,
                "tid": event.thread_id or 1,
                "args": {
                    "filename": event.filename,
                    "lineno": event.lineno,
                    "module": event.module,
                    "event_id": event.event_id,
                    "parent_id": event.parent_id,
                },
            }

            trace_events.append(trace_event)

        data = {
            "traceEvents": trace_events,
            "displayTimeUnit": "ms",
            "metadata": {
                "source": "ModelDiet TraceProfiler",
                "schema_version": "1.0",
            },
        }

        output_path.write_text(
            json.dumps(data, indent=4),
            encoding="utf-8",
        )


class CSVExporter(BaseExporter):
    """Export aggregated function metrics as CSV."""

    def export(
        self,
        result: TraceResult,
        path: str | Path,
    ) -> None:
        output_path = self._prepare_path(path)

        fieldnames = [
            "function_name",
            "call_count",
            "total_inclusive_time_ms",
            "total_exclusive_time_ms",
            "average_duration_ms",
            "average_exclusive_duration_ms",
            "min_duration_ms",
            "max_duration_ms",
        ]

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            for metric in result.metrics.get_function_statistics().values():
                writer.writerow({
                    "function_name": metric.function_name,
                    "call_count": metric.call_count,
                    "total_inclusive_time_ms": (
                        metric.total_inclusive_time * 1000
                    ),
                    "total_exclusive_time_ms": (
                        metric.total_exclusive_time * 1000
                    ),
                    "average_duration_ms": (
                        metric.average_duration * 1000
                    ),
                    "average_exclusive_duration_ms": (
                        metric.average_exclusive_duration * 1000
                    ),
                    "min_duration_ms": (
                        metric.min_duration * 1000
                        if metric.min_duration is not None
                        else None
                    ),
                    "max_duration_ms": (
                        metric.max_duration * 1000
                        if metric.max_duration is not None
                        else None
                    ),
                })


class TraceExporter:
    """Convenience interface for exporting profiling results."""

    EXPORTERS = {
        "json": JSONExporter,
        "chrome": ChromeTraceExporter,
        "chrome_trace": ChromeTraceExporter,
        "csv": CSVExporter,
    }

    @classmethod
    def export(
        cls,
        result: TraceResult,
        path: str | Path,
        format: str | None = None,
    ) -> None:
        """Export a profiling result.

        Args:
            result: Completed TraceResult.
            path: Output file path.
            format: Export format. If omitted, inferred from extension.
        """

        output_path = Path(path)

        if format is None:
            format = output_path.suffix.lower().lstrip(".")

        format = format.lower()

        exporter_class = cls.EXPORTERS.get(format)

        if exporter_class is None:
            supported = ", ".join(cls.EXPORTERS)

            raise ValueError(
                f"Unsupported export format: {format}. "
                f"Supported formats: {supported}"
            )

        exporter = exporter_class()

        exporter.export(result, output_path)
