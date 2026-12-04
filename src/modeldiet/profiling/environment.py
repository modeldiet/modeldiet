"""Collect optional host context without importing machine learning libraries."""

import os
import platform
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import psutil


def collect_environment() -> dict[str, Any]:
    """Return Python, OS, CPU, RAM, library and threading metadata."""
    libraries: dict[str, str | None] = {}
    for distribution in (
        "modeldiet",
        "psutil",
        "numpy",
        "pandas",
        "scikit-learn",
        "xgboost",
    ):
        try:
            libraries[distribution] = version(distribution)
        except PackageNotFoundError:
            libraries[distribution] = None

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine_architecture": platform.machine(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "total_ram_gib": psutil.virtual_memory().total / 1024**3,
        "library_versions": libraries,
        "thread_environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "BLIS_NUM_THREADS",
            )
        },
    }
