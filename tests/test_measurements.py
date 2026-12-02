"""Tests for profiling measurements and custom measurement strategies."""

import numpy as np
import pytest

from modeldiet.model import Model
from modeldiet.profiling.measurements import (
    BaseMeasurement,
    LatencyMeasurement,
    ProcessRSSMeasurement,
    SerializationMeasurement,
    TracedAllocationMeasurement,
)


class DummyEstimator:
    """Simple estimator that always predicts zero."""

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


class FixedMeasurement(BaseMeasurement):
    """Measurement strategy that returns predefined results."""

    def __init__(self, result):
        self.result = result
        self.calls = 0

    def measure(self, model, X=None):
        self.calls += 1
        return self.result


@pytest.fixture
def estimator():
    return DummyEstimator()


@pytest.fixture
def X():
    return np.ones((5, 3))


class TestLatencyMeasurement:
    """Test latency measurements and input validation."""

    def test_latency_percentiles(self, estimator, X):
        measurement = LatencyMeasurement(warmup_iterations=1)
        result = measurement.measure(estimator, X)

        assert result["sample_count"] == 5
        assert result["mean_ms"] >= 0
        assert result["p50_ms"] >= 0
        assert result["p99_ms"] >= 0

    @pytest.mark.parametrize(
        "X, error_message",
        [
            (np.empty((0, 3)), "at least one sample"),
            (np.ones(3), "2D"),
        ],
        ids=["empty_input", "non_2d_input"],
    )
    def test_invalid_input(self, estimator, X, error_message):
        measurement = LatencyMeasurement()

        with pytest.raises(ValueError, match=error_message):
            measurement.measure(estimator, X)

    def test_subclassing(self):
        class CustomLatencyMeasurement(LatencyMeasurement):
            pass

        assert isinstance(CustomLatencyMeasurement(), LatencyMeasurement)


class TestTracedAllocationMeasurement:
    """Test Python memory allocation measurements."""

    def test_measurement_without_latency_timer(self, estimator, X):
        measurement = TracedAllocationMeasurement()
        result = measurement.measure(estimator, X)

        assert result["traced_peak_inference_allocation_mb"] >= 0


class TestProcessRSSMeasurement:
    """Test process memory measurements."""

    def test_rss_measurements(self, estimator, X):
        measurement = ProcessRSSMeasurement()
        result = measurement.measure(estimator, X)

        rss_before = result["rss_before_inference_mb"]
        rss_after = result["rss_after_inference_mb"]
        rss_delta = result["rss_delta_mb"]

        assert rss_before > 0
        assert rss_after > 0
        assert rss_delta == pytest.approx(rss_after - rss_before)


class TestSerializationMeasurement:
    """Test model serialization measurements."""

    def test_measurement_without_input(self, estimator):
        measurement = SerializationMeasurement()
        result = measurement.measure(estimator)

        assert result["serialized_model_size_mb"] > 0
        assert result["serialization_format"] == "pickle"


class TestCustomMeasurements:
    """Test custom measurement strategies and Model compatibility."""

    def test_model_accepts_custom_measurements(self, estimator):
        latency = FixedMeasurement(
            {
                "mean_ms": 1.0,
                "p50_ms": 0.9,
                "p90_ms": 1.1,
                "p95_ms": 1.2,
                "p99_ms": 1.5,
                "sample_count": 4,
            }
        )

        allocation = FixedMeasurement({"traced_peak_inference_allocation_mb": 2.0})

        rss = FixedMeasurement(
            {
                "rss_before_inference_mb": 50.0,
                "rss_after_inference_mb": 51.0,
                "rss_delta_mb": 1.0,
            }
        )

        serialization = FixedMeasurement(
            {
                "serialized_model_size_mb": 0.25,
                "serialization_format": "test",
            }
        )

        with pytest.warns(
            DeprecationWarning,
            match="deprecated benchmark compatibility",
        ):
            model = Model(
                latency_measurement=latency,
                allocation_measurement=allocation,
                rss_measurement=rss,
                serialization_measurement=serialization,
            )

        model.clf = estimator
        result = model.profile_execution(np.ones((4, 2)))

        expected_measurements = [
            "latency",
            "allocation",
            "process_memory",
            "serialization",
        ]

        assert list(result) == expected_measurements

        assert model.mean_inference_latency == 1.0
        assert model.traced_peak_inference_allocation_mb == 2.0
        assert model.rss_after_inference_mb == 51.0
        assert model.rss_delta_mb == 1.0
        assert model.serialized_model_size == 0.25

        assert latency.calls == 1
        assert allocation.calls == 1
        assert rss.calls == 1
        assert serialization.calls == 1
