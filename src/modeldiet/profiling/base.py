"""Measurement strategy interface."""

from abc import ABC, abstractmethod
from typing import Any

from modeldiet.workloads.base import BaseWorkload


class BaseMeasurement(ABC):
    """Measure an executable workload and return JSON-compatible values."""

    name: str

    @abstractmethod
    def measure(self, workload: BaseWorkload) -> dict[str, Any]:
        """Run the strategy and return its named metric values."""

    def configuration(self) -> dict[str, Any]:
        """Return options that affect interpretation or reproduction."""
        return {}
