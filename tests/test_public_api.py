"""Tests for the public profiling API, input handling, and exports."""

import json
import subprocess
import sys

import numpy as np
import pytest

from modeldiet import ProfileResult, profile
from modeldiet.profiling.measurements import BaseMeasurement, LatencyMeasurement


class EchoModel:
    """Dummy model that records inputs received during prediction."""

    def __init__(self):
        self.seen = []

    def predict(self, X):
        self.seen.append(X)
        return [0] * len(X)


class CustomMeasurement(BaseMeasurement):
    """Measurement strategy that returns a predefined score."""

    name = "custom"

    def measure(self, model, X=None):
        return {"score": 2.0}


class FailingMeasurement(BaseMeasurement):
    """Measurement strategy that raises an exception."""

    name = "failure"

    def measure(self, model, X=None):
        raise ValueError("broken")


@pytest.fixture
def model():
    return EchoModel()


class TestProfile:
    """Test the public profiling API and default measurements."""

    def test_default_measurements_and_metadata(self, model):
        result = profile(model, np.ones((3, 2)))

        assert isinstance(result, ProfileResult)
        assert list(result.measurements) == ["latency"]

        mean_latency = result.measurements["latency"].metrics["mean_ms"]

        assert mean_latency.definition.unit == "ms"

    def test_latency_measurement_type(self):
        assert isinstance(LatencyMeasurement(), BaseMeasurement)


class TestProfileInputs:
    """Test supported input types and preservation during prediction."""

    @pytest.mark.parametrize(
        "X",
        [
            np.ones((3, 2)),
            [[1, 2], [3, 4], [5, 6]],
        ],
        ids=["numpy_array", "python_list"],
    )
    def test_input_type_preservation(self, model, X):
        profile(model, X)

        for prediction_input in model.seen:
            assert type(prediction_input) is type(X)

    def test_dataframe_input_preservation(self, model):
        pd = pytest.importorskip("pandas")

        X = pd.DataFrame(
            {
                "a": [1, 2],
                "b": [3, 4],
            }
        )

        profile(model, X)

        for prediction_input in model.seen:
            assert isinstance(prediction_input, pd.DataFrame)


class TestCustomMeasurements:
    """Test custom measurement strategies and error handling."""

    def test_custom_measurement(self, model):
        result = profile(
            model,
            [[1, 2]],
            measurements=[CustomMeasurement()],
        )

        measurement = result.measurements["custom"]

        assert measurement.metrics["score"].value == 2.0

    def test_duplicate_measurement_names(self, model):
        measurements = [
            CustomMeasurement(),
            CustomMeasurement(),
        ]

        with pytest.raises(ValueError, match="unique"):
            profile(model, [[1, 2]], measurements=measurements)

    def test_default_error_policy(self, model):
        with pytest.raises(RuntimeError, match="failure"):
            profile(
                model,
                [[1, 2]],
                measurements=[FailingMeasurement()],
            )

    def test_record_error_policy(self, model):
        result = profile(
            model,
            [[1, 2]],
            measurements=[FailingMeasurement()],
            on_error="record",
        )

        measurement = result.measurements["failure"]

        assert measurement.error.message == "broken"


class TestProfileExports:
    """Test serialization of profiling results."""

    def test_json_and_markdown_exports(self, model, tmp_path):
        result = profile(model, [[1, 2]])

        json_path = tmp_path / "profile.json"
        markdown_path = tmp_path / "profile.md"

        result.to_json(json_path)
        result.to_markdown(markdown_path)

        json_report = json.loads(json_path.read_text(encoding="utf-8"))
        markdown_report = markdown_path.read_text(encoding="utf-8")

        assert json_report["schema_version"] == 1
        assert "latency.mean" in markdown_report


class TestOptionalDependencies:
    """Test isolation from optional ML dependencies."""

    def test_import_without_optional_dependencies(self):
        code = """
import sys
import modeldiet

assert "sklearn" not in sys.modules
assert "xgboost" not in sys.modules
"""

        result = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr
