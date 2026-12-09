
from __future__ import annotations

import sys
import threading
import time

from collections.abc import Callable
from types import FrameType
from typing import Any

from modeldiet.profiling.trace.events import TraceEvent


class TraceCollector:
    """Collect Python function execution events.

    Uses sys.setprofile() to observe function calls and returns.
    Each invocation is recorded as an individual TraceEvent.

    The collector preserves parent-child relationships using
    a thread-local execution stack.
    """

    def __init__(
        self,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
    ) -> None:
        self.include = include
        self.exclude = exclude or []

        self.events: list[TraceEvent] = []

        self._event_id = 0
        self._lock = threading.Lock()
        self._local = threading.local()

        self._active = False
        self._previous_profile: Callable[..., Any] | None = None

    def start(self) -> None:
        """Start collecting function execution events."""

        if self._active:
            raise RuntimeError("TraceCollector is already active.")

        self._previous_profile = sys.getprofile()
        self._active = True

        sys.setprofile(self._profile)

    def stop(self) -> None:
        """Stop collecting and restore the previous profiler."""

        if not self._active:
            return

        sys.setprofile(self._previous_profile)

        self._active = False

    def _get_stack(self) -> list[TraceEvent]:
        """Return the execution stack for the current thread."""

        if not hasattr(self._local, "stack"):
            self._local.stack = []

        return self._local.stack

    def _next_event_id(self) -> int:
        """Generate a thread-safe event ID."""

        with self._lock:
            self._event_id += 1
            return self._event_id

    def _should_include(self, frame: FrameType) -> bool:
        """Determine whether a function should be recorded."""

        module = frame.f_globals.get("__name__", "")
        filename = frame.f_code.co_filename

        # Avoid recording the profiler's own implementation.
        if "/modeldiet/profiling/trace/" in filename.replace("\\", "/"):
            return False

        if self.exclude:
            if any(
                module == name or module.startswith(name + ".")
                for name in self.exclude
            ):
                return False

        if self.include:
            return any(
                module == name or module.startswith(name + ".")
                for name in self.include
            )

        return True

    def _profile(
        self,
        frame: FrameType,
        event: str,
        arg: Any,
    ) -> None:
        """Handle Python profiling events."""

        if event == "call":
            self._on_call(frame)

        elif event == "return":
            self._on_return(frame)

    def _on_call(self, frame: FrameType) -> None:
        """Record a function invocation."""

        if not self._should_include(frame):
            return

        stack = self._get_stack()

        parent_id = stack[-1].event_id if stack else None

        event = TraceEvent(
            event_id=self._next_event_id(), #type: ignore
            parent_id=parent_id, #type: ignore
            event_type="function",
            name=frame.f_code.co_name,
            filename=frame.f_code.co_filename,
            lineno=frame.f_code.co_firstlineno,
            module=frame.f_globals.get("__name__"),
            start_time=time.perf_counter(),
            end_time=None,
            thread_id=threading.get_ident(),
        )

        with self._lock:
            self.events.append(event)

        stack.append(event)

    def _on_return(self, frame: FrameType) -> None:
        """Close a function invocation."""

        stack = self._get_stack()

        if not stack:
            return

        # Find the matching active invocation.
        # This also handles stack unwinding.
        for index in range(len(stack) - 1, -1, -1):
            event = stack[index]

            if (
                event.filename == frame.f_code.co_filename
                and event.name == frame.f_code.co_name
                and event.lineno == frame.f_code.co_firstlineno
            ):
                event.end_time = time.perf_counter()

                del stack[index:]
                return

    def get_events(self) -> list[TraceEvent]:
        """Return collected events."""

        with self._lock:
            return list(self.events)

    def clear(self) -> None:
        """Clear collected events."""

        with self._lock:
            self.events.clear()
            self._event_id = 0
