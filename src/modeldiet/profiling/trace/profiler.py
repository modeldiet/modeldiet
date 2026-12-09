
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from modeldiet.profiling.trace.collector import TraceCollector
from modeldiet.profiling.trace.result import TraceResult


class TraceProfiler:
    """Public interface for ModelDiet's Python trace profiler.

    Example:
        profiler = TraceProfiler()

        with profiler.trace():
            driver(X)

        result = profiler.results()
        result.print_tree()
        result.export("trace.json")
    """

    def __init__(
        self,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
    ) -> None:
        self.include = include
        self.exclude = exclude

        self._collector: TraceCollector | None = None
        self._result: TraceResult | None = None

        self._is_running = False
        self._has_completed = False

    @contextmanager
    def trace(self) -> Iterator[TraceProfiler]:
        """Profile the execution inside the context manager."""

        self.start()

        try:
            yield self
        finally:
            self.stop()

        return

    def start(self) -> None:
        """Start a profiling session."""

        if self._is_running:
            raise RuntimeError(
                "TraceProfiler is already running."
            )

        if self._has_completed:
            raise RuntimeError(
                "This TraceProfiler session has already completed. "
                "Create a new TraceProfiler instance for another run."
            )

        self._collector = TraceCollector(
            include=self.include,
            exclude=self.exclude,
        )

        self._collector.start()

        self._is_running = True

    def stop(self) -> TraceResult:
        """Stop profiling and generate the profiling result."""

        if not self._is_running:
            raise RuntimeError(
                "TraceProfiler is not currently running."
            )

        assert self._collector is not None

        try:
            self._collector.stop()

            events = self._collector.get_events()

            self._result = TraceResult(events)

            self._has_completed = True

            return self._result

        finally:
            self._is_running = False

    def results(self) -> TraceResult:
        """Return the completed profiling result."""

        if self._is_running:
            raise RuntimeError(
                "Profiling is still running. "
                "Call results() after the trace context exits."
            )

        if self._result is None:
            raise RuntimeError(
                "No profiling results available. "
                "Use profiler.trace() before requesting results."
            )

        return self._result

    def reset(self) -> None:
        """Reset the profiler to allow another profiling session."""

        if self._is_running:
            raise RuntimeError(
                "Cannot reset a running profiler."
            )

        self._collector = None
        self._result = None
        self._has_completed = False

    def print_tree(self) -> None:
        """Print the execution tree."""

        self.results().print_tree()

    def print_summary(self) -> None:
        """Print execution metrics."""

        self.results().print_summary()

    def export(
        self,
        path: str | Path,
        indent: int = 4,
    ) -> None:
        """Export the profiling result to JSON."""

        self.results().export(
            path=path,
            indent=indent,
        )

    @property
    def is_running(self) -> bool:
        """Whether a profiling session is currently active."""

        return self._is_running

    @property
    def is_completed(self) -> bool:
        """Whether a profiling session has completed."""

        return self._has_completed

    def __enter__(self) -> TraceProfiler:
        self.start()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> bool:
        self.stop()

        # Never suppress exceptions from the profiled code.
        return False

    def __repr__(self) -> str:
        return (
            f"TraceProfiler("
            f"running={self._is_running}, "
            f"completed={self._has_completed})"
        )
