"""Tests for benchmark measurements and report generation."""

import json

import numpy as np
import pytest

from modeldiet.benchmark import worker
from modeldiet.profiling.isolated_runner import run_model


class DummyClassifier:
    """Simple classifier that predicts the first observed class."""

    def fit(self, X, y):
        self.class_value = int(y[0])
        return self

    def predict(self, X):
        return np.full(len(X), self.class_value, dtype=int)


@pytest.fixture
def dataset():
    """Create a deterministic training and testing dataset."""
    X_train = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
        ]
    )
    X_test = np.array(
        [
            [9.0, 10.0],
            [11.0, 12.0],
        ]
    )

    y_train = np.array([0, 0, 1, 1])
    y_test = np.array([0, 1])

    return X_train, X_test, X_train, X_test, y_train, y_test


@pytest.fixture
def benchmark_result(tmp_path, monkeypatch, dataset):
    """Run the benchmark using a dummy classifier and dataset."""
    monkeypatch.setattr(
        worker,
        "create_model",
        lambda *args, **kwargs: DummyClassifier(),
    )
    monkeypatch.setattr(
        worker,
        "load_dataset",
        lambda *args, **kwargs: dataset,
    )

    output_path = tmp_path / "result.json"
    results = run_model("lr", output_path)

    return results, output_path


class TestBenchmarkWorker:
    """Test benchmark execution, measurements, and JSON reports."""

    def test_training_and_deserialization_times(self, benchmark_result):
        results, _ = benchmark_result

        assert results["training_time"] >= 0
        assert results["loading_time"] >= 0

    def test_accuracy_and_profile_measurements(self, benchmark_result):
        results, _ = benchmark_result

        assert results["accuracy"] == 0.5
        assert results["model"] == "lr"

        measurements = results["measurement_details"]

        latency = measurements["latency"]
        allocation = measurements["allocation"]
        serialization = measurements["serialization"]

        assert latency["sample_count"] == 2
        assert latency["mean_ms"] >= 0
        assert allocation["traced_peak_inference_allocation_mb"] >= 0
        assert serialization["serialization_format"] == "pickle"

    def test_output_json_retains_report_fields(self, benchmark_result):
        results, output_path = benchmark_result

        saved_results = json.loads(output_path.read_text(encoding="utf-8"))

        expected_fields = {
            "model",
            "training_time",
            "loading_time",
            "accuracy",
            "mean_inference_latency",
            "p50_latency",
            "p90_latency",
            "p95_latency",
            "p99_latency",
            "traced_peak_inference_allocation_mb",
            "rss_before_inference_mb",
            "rss_after_inference_mb",
            "rss_delta_mb",
            "serialized_model_size",
            "measurement_details",
            "environment",
        }

        assert expected_fields.issubset(saved_results)
        assert saved_results == results
        assert saved_results["environment"]["python_version"]
