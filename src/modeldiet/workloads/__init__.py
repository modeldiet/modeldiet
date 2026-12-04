"""Workloads accepted by the profiling engine."""

from modeldiet.workloads.base import BaseWorkload
from modeldiet.workloads.estimator import EstimatorWorkload
from modeldiet.workloads.function import FunctionWorkload

__all__ = ["BaseWorkload", "EstimatorWorkload", "FunctionWorkload"]
