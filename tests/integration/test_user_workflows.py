"""End-to-end tests for ModelDiet user workflows."""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from modeldiet import ProfileResult, profile
from modeldiet.benchmark import run_repeated_benchmark

pytestmark = pytest.mark.integration


def _read_json(path):
    """Read and deserialize a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


class TestProfileWorkflow:
    """Test model profiling and report generation."""

    def test_fitted_random_forest_profile_and_exports(self, tmp_path):
        rng = np.random.default_rng(42)

        X = rng.random((40, 5))
        y = rng.integers(0, 2, size=40)

        model = RandomForestClassifier(
            n_estimators=10,
            random_state=42,
        )
        model.fit(X, y)

        assert hasattr(model, "estimators_")

        result = profile(
            model=model,
            X=X[:8],
            include_environment=True,
        )

        # Check profile metadata.
        assert isinstance(result, ProfileResult)
        assert result.model_class == "RandomForestClassifier"
        assert result.sample_count == 8
        assert result.feature_count == 5
        assert result.environment is not None

        expected_environment_keys = {
            "python_version",
            "platform",
            "numpy_version",
        }

        assert expected_environment_keys <= result.environment.keys()

        # Check latency measurements.
        latency = result.measurements["latency"]

        assert latency.succeeded

        expected_identifiers = {
            "mean_ms": "latency.mean",
            "p50_ms": "latency.p50",
            "p90_ms": "latency.p90",
            "p95_ms": "latency.p95",
            "p99_ms": "latency.p99",
        }

        for metric_name, expected_identifier in expected_identifiers.items():
            metric = latency.metrics[metric_name]

            assert math.isfinite(metric.value)
            assert metric.value >= 0
            assert metric.definition.identifier == expected_identifier
            assert metric.definition.unit == "ms"

        sample_count = latency.metrics["sample_count"]

        assert sample_count.value == 8
        assert sample_count.definition.unit == "count"

        # Export profiling results.
        json_path = tmp_path / "profile.json"
        markdown_path = tmp_path / "profile.md"

        result.to_json(json_path)
        result.to_markdown(markdown_path)

        # Check JSON export.
        exported_profile = _read_json(json_path)

        assert exported_profile["model_class"] == "RandomForestClassifier"
        assert exported_profile["sample_count"] == 8
        assert exported_profile["feature_count"] == 5
        assert exported_profile["environment"]

        exported_latency = exported_profile["measurements"]["latency"]
        mean_metric = exported_latency["metrics"]["mean_ms"]

        assert mean_metric["definition"]["identifier"] == "latency.mean"

        # Check Markdown export.
        markdown_report = markdown_path.read_text(encoding="utf-8")

        assert "RandomForestClassifier" in markdown_report
        assert "latency.mean" in markdown_report
        assert "Single-row predict duration" in markdown_report
        assert "## Environment" in markdown_report


class TestBenchmarkWorkflow:
    """Test benchmark execution, output files, and CLI entry points."""

    def test_real_logistic_regression_benchmark_subprocess(self, tmp_path, monkeypatch):
        output_dir = tmp_path / "benchmark-output"
        monkeypatch.chdir(tmp_path)

        benchmark_summary = run_repeated_benchmark(
            "lr",
            repetitions=1,
            output_dir=output_dir,
        )

        raw_path = output_dir / "raw_runs" / "lr_run_1.json"
        summary_path = output_dir / "summaries" / "lr_summary.json"

        assert raw_path.is_file()
        assert summary_path.is_file()

        raw_results = _read_json(raw_path)
        exported_summary = _read_json(summary_path)

        # Check benchmark metadata and execution times.
        assert raw_results["model"] == "lr"
        assert raw_results["training_time"] >= 0
        assert raw_results["loading_time"] >= 0

        # Check inference measurements.
        expected_metrics = (
            "mean_inference_latency",
            "p99_latency",
            "traced_peak_inference_allocation_mb",
        )

        for metric_name in expected_metrics:
            metric_value = raw_results[metric_name]

            assert math.isfinite(metric_value)
            assert metric_value >= 0

        assert raw_results["measurement_details"]

        latency = raw_results["measurement_details"]["latency"]

        assert latency["mean_ms"] >= 0
        assert latency["p99_ms"] >= 0
        assert raw_results["environment"]

        # Check the exported benchmark summary.
        assert "mean_inference_latency" in exported_summary

        exported_mean = exported_summary["mean_inference_latency"]["mean"]
        returned_mean = benchmark_summary["mean_inference_latency"]["mean"]

        assert exported_mean >= 0
        assert returned_mean == exported_mean

        # Check that only the expected files are generated.
        generated_files = {
            path.resolve() for path in output_dir.rglob("*") if path.is_file()
        }

        expected_files = {
            raw_path.resolve(),
            summary_path.resolve(),
        }

        assert generated_files == expected_files
        assert not (Path.cwd() / "results").exists()

    def test_real_random_forest_benchmark_subprocess(self, tmp_path):
        output_dir = tmp_path / "rf-benchmark"

        run_repeated_benchmark(
            "rf",
            repetitions=1,
            output_dir=output_dir,
        )

        raw_path = output_dir / "raw_runs" / "rf_run_1.json"
        summary_path = output_dir / "summaries" / "rf_summary.json"

        raw_results = _read_json(raw_path)
        benchmark_summary = _read_json(summary_path)

        mean_latency = raw_results["mean_inference_latency"]

        assert raw_results["model"] == "rf"
        assert math.isfinite(mean_latency)
        assert mean_latency >= 0
        assert benchmark_summary["mean_inference_latency"]["mean"] >= 0

    @pytest.mark.parametrize(
        "module_path",
        [
            "modeldiet.profiling.isolated_runner",
            "modeldiet.benchmark.worker",
        ],
    )
    def test_benchmark_worker_cli_paths_run_successfully(self, module_path, tmp_path):
        module_name = module_path.rsplit(".", 1)[-1]
        output_path = tmp_path / f"{module_name}.json"

        command = [
            sys.executable,
            "-m",
            module_path,
            "--model",
            "lr",
            "--output",
            str(output_path),
        ]

        result = subprocess.run(
            command,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0, (
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )

        benchmark_results = _read_json(output_path)

        assert benchmark_results["model"] == "lr"
