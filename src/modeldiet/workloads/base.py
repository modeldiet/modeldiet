"""Executable workload interface."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from typing import Any


class BaseWorkload(ABC):
    """Expose the invocations that one measurement pass should run."""

    @abstractmethod
    def execute(self) -> Any:
        """Execute the workload and return its result."""

    def calls(self) -> Iterator[Callable[[], Any]]:
        """Yield one pass of bound invocations, yielding at least one call."""
        yield self.execute
