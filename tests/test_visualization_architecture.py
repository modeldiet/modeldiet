"""Tests for visualization data, charts, reports, and user interfaces."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from modeldiet.visualization.data import (
    metric_number,
    metric_value,
    number,
    validate_results,
)


def sample_mapping(value: float = 2.0) -> dict:
    """Create a sample profiling result for visualization tests."""
    return {
        "accuracy": 0.9,
        "loading_time": 0.1,
        "latency_observations_ms": [1.0, 2.0, 3.0],
        "measurement_details": {
            "latency": {
                "mean_ms": value,
                "p50_ms": 1.0,
                "p95_ms": 2.0,
                "p99_ms": 3.0,
            },
            "process_memory": {
                "rss_before_inference_mb": 10,
                "rss_after_inference_mb": 11,
                "rss_delta_mb": 1,
            },
            "allocation": {
                "traced_peak_inference_allocation_mb": 4,
            },
            "serialization": {
                "serialized_model_size_mb": 0.5,
            },
        },
        "environment": {
            "python_version": "fixture",
        },
    }


@pytest.fixture
def visualizer():
    """Create a visualizer containing two model profiling results."""
    pytest.importorskip("plotly")

    from modeldiet.visualization import ModelDietVisualizer

    results = {
        "A": sample_mapping(),
        "B": sample_mapping(1.5),
    }

    return ModelDietVisualizer(results, theme="dark")


class TestVisualizationData:
    """Test shared metric accessors and result validation."""

    def test_metric_accessors(self):
        record = sample_mapping()

        assert metric_value(record, "process_rss", "rss_after_inference_mb") == 11
        assert metric_number(record, "latency", "mean_ms") == 2

    @pytest.mark.parametrize(
        "value",
        [True, math.inf, math.nan],
        ids=["boolean", "infinity", "nan"],
    )
    def test_invalid_numeric_values(self, value):
        assert number(value) is None

    def test_zero_value(self):
        assert number(0) == 0

    def test_missing_metric(self):
        assert metric_value({}, "latency", "p99_ms") is None

    def test_invalid_result_type(self):
        with pytest.raises(TypeError, match="mapping"):
            validate_results([])

    def test_empty_model_name(self):
        with pytest.raises(ValueError, match="non-empty"):
            validate_results({"": {}})


class TestVisualizer:
    """Test public chart methods and visualization behavior."""

    def test_public_figure_methods(self, visualizer):
        figures = [
            visualizer.plot_latency_comparison(),
            visualizer.plot_mean_latency(),
            visualizer.plot_latency_distribution(),
            visualizer.plot_latency_distribution(chart_type="box"),
            visualizer.plot_latency_distribution(chart_type="violin"),
            visualizer.plot_memory_comparison(),
            visualizer.plot_python_memory(),
            visualizer.plot_loading_time(),
            visualizer.plot_artifact_size(),
            visualizer.plot_accuracy_latency(),
            visualizer.plot_normalized_comparison(
                ["p99_ms"],
                baseline="A",
            ),
            visualizer.compare_models("A", "B"),
        ]

        for figure in figures:
            assert hasattr(figure, "write_html")
            assert figure.layout.paper_bgcolor == "#111827"

    def test_available_metrics(self, visualizer):
        assert visualizer.available_metrics["p99_ms"] == ["A", "B"]

    def test_generate_report(self, visualizer, tmp_path):
        output_path = tmp_path / "report.html"
        report = visualizer.generate_report(output_path)

        assert report.exists()

    @pytest.mark.parametrize(
        "models, error_message",
        [
            (["A", "A"], "duplicate"),
            (["C"], "Unknown model"),
        ],
        ids=["duplicate_models", "unknown_model"],
    )
    def test_invalid_model_selection(self, visualizer, models, error_message):
        with pytest.raises(ValueError, match=error_message):
            visualizer.plot_mean_latency(models=models)

    def test_invalid_chart_type(self, visualizer):
        with pytest.raises(ValueError, match="chart_type"):
            visualizer.plot_latency_distribution(chart_type="ridge")

    def test_invalid_baseline(self, visualizer):
        with pytest.raises(ValueError, match="baseline"):
            visualizer.plot_normalized_comparison(
                ["p99_ms"],
                baseline="C",
            )

    def test_unknown_metric(self, visualizer):
        with pytest.raises(ValueError, match="Unknown metric"):
            visualizer.plot_normalized_comparison(
                ["unknown"],
                baseline="A",
            )

    def test_normalization_with_zero_baseline(self):
        pytest.importorskip("plotly")

        from modeldiet.visualization import ModelDietVisualizer

        baseline = sample_mapping()
        baseline["measurement_details"]["latency"]["p99_ms"] = 0

        results = {
            "baseline": baseline,
            "other": sample_mapping(),
        }

        visualizer = ModelDietVisualizer(results)

        figure = visualizer.plot_normalized_comparison(
            ["p99_ms"],
            baseline="baseline",
        )

        assert list(figure.data[0].y) == [None, None]
        assert any(
            "zero" in annotation.text for annotation in figure.layout.annotations
        )


class TestHTMLReport:
    """Test environment metadata and HTML escaping in reports."""

    def test_environment_metadata_and_html_escaping(self, tmp_path):
        pytest.importorskip("plotly")

        from modeldiet.visualization.html_report import write_html_report

        first_model = sample_mapping()
        second_model = sample_mapping()
        second_model["environment"]["python_version"] = "other"

        results = {
            "<A>": first_model,
            "B": second_model,
        }

        report = write_html_report(
            results,
            tmp_path / "report.html",
            experiment_name="<script>safe</script>",
        )

        content = report.read_text(encoding="utf-8")

        assert "<h3>&lt;A&gt;</h3>" in content
        assert content.count("Environment · Python Version") == 2
        assert ">other</dd>" in content
        assert "&lt;script&gt;safe&lt;/script&gt;" in content
        assert "<script>safe</script>" not in content


class TestVisualizationCLI:
    """Test report generation through the command-line interface."""

    def test_cli_uses_public_facade(self, monkeypatch, tmp_path, capsys):
        pytest.importorskip("plotly")

        from modeldiet.visualization import cli

        source_path = tmp_path / "a.json"
        output_path = tmp_path / "cli.html"

        result = sample_mapping()
        result["model"] = "A"

        source_path.write_text(
            json.dumps(result),
            encoding="utf-8",
        )

        arguments = [
            "modeldiet",
            "visualize",
            str(source_path),
            "--output",
            str(output_path),
        ]

        monkeypatch.setattr("sys.argv", arguments)

        cli.main()

        assert output_path.exists()
        assert str(output_path) in capsys.readouterr().out


class TestDesktopVisualization:
    """Test desktop access to shared profiling metrics."""

    @pytest.mark.parametrize(
        "metric_name, expected_value",
        [
            ("accuracy", 0.9),
            ("loading", 0.1),
            ("p99", 3),
            ("rss_after", 11),
        ],
    )
    def test_metric_accessor(self, metric_name, expected_value):
        from modeldiet.visualization.desktop import _value

        record = sample_mapping()

        assert _value(record, metric_name) == expected_value


class FakeModel:
    """Dummy model used to test demo profiling."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return [0] * len(X)


class TestVisualizationDemo:
    """Test demo profiling without running training benchmarks."""

    def test_profile_selection(self, monkeypatch):
        from modeldiet.visualization import demo

        X = [[float(index), 1.0] for index in range(12)]
        y = [0] * 6 + [1] * 6

        monkeypatch.setattr(
            demo,
            "_dataset",
            lambda name: (X, y),
        )
        monkeypatch.setattr(
            demo,
            "_model",
            lambda name: FakeModel(),
        )

        metric_names = [
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "sample_count",
            "rss_before_inference_mb",
            "rss_after_inference_mb",
            "rss_delta_mb",
            "traced_peak_inference_allocation_mb",
            "serialized_model_size_mb",
        ]

        metrics = {name: SimpleNamespace(value=1.0) for name in metric_names}

        measurement = SimpleNamespace(metrics=metrics)

        measurement_names = [
            "latency",
            "process_rss",
            "python_traced_allocation",
            "pickle_size",
        ]

        measurements = {name: measurement for name in measurement_names}

        profile_result = SimpleNamespace(
            measurements=measurements,
            environment={"python_version": "test"},
            sample_count=9,
            model_class="FakeModel",
            model_module="test",
        )

        monkeypatch.setattr(
            demo,
            "profile",
            lambda *args, **kwargs: profile_result,
        )

        results = demo._profile_selection("fixture", ["Fake"])

        model_result = results["Fake"]

        assert model_result["sample_count"] == 9
        assert model_result["model_configuration"]["class"] == "FakeModel"
