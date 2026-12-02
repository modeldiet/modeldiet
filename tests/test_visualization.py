"""Tests for visualization charts, reports, and optional dependencies."""

import importlib.util
import json
import subprocess
import sys
import textwrap

import pytest

from modeldiet.result import (
    MeasurementResult,
    MetricDefinition,
    MetricValue,
    ProfileResult,
)

HAS_PLOTLY = importlib.util.find_spec("plotly") is not None


def _measurement(name, values):
    """Create a measurement result from predefined metric values."""
    metrics = {}

    for key, value, unit in values:
        definition = MetricDefinition(
            f"{name}.{key}",
            unit,
            key,
            "fixture",
        )
        metrics[key] = MetricValue(definition, value)

    return MeasurementResult(name, metrics)


def _profile(model, p50, p95, p99, rss=20.0, traced=1.0, size=0.5):
    """Create a sample profiling result for visualization tests."""
    measurements = {
        "latency": _measurement(
            "latency",
            [
                ("p50_ms", p50, "ms"),
                ("p95_ms", p95, "ms"),
                ("p99_ms", p99, "ms"),
                ("sample_count", 100, "count"),
            ],
        ),
        "process_rss": _measurement(
            "process_rss",
            [
                ("rss_before_inference_mb", rss, "MiB"),
                ("rss_after_inference_mb", rss + 1, "MiB"),
                ("rss_delta_mb", 1, "MiB"),
            ],
        ),
        "python_traced_allocation": _measurement(
            "python_traced_allocation",
            [
                ("traced_peak_inference_allocation_mb", traced, "MiB"),
            ],
        ),
        "pickle_size": _measurement(
            "pickle_size",
            [
                ("serialized_model_size_mb", size, "MiB"),
            ],
        ),
    }

    return ProfileResult(
        schema_version=1,
        measurements=measurements,
        model_class=model,
        model_module="fixture",
        input_type="ndarray",
        sample_count=100,
        feature_count=4,
        environment={
            "python_version": "3.test",
            "processor": "fixture",
        },
    )


@pytest.fixture
def comparison_results():
    """Create profiling results for two models."""
    return {
        "A": {
            "accuracy": 0.90,
            "loading_time": 0.2,
            "measurement_details": {
                "latency": {
                    "mean_ms": 1.0,
                    "p50_ms": 0.8,
                    "p95_ms": 1.5,
                    "p99_ms": 2.0,
                },
                "process_memory": {
                    "rss_after_inference_mb": 50,
                    "rss_before_inference_mb": 49,
                    "rss_delta_mb": 1,
                },
                "allocation": {
                    "traced_peak_inference_allocation_mb": 3,
                },
                "serialization": {
                    "serialized_model_size_mb": 0.4,
                },
            },
        },
        "B": {
            "accuracy": 0.92,
            "loading_time": 0.1,
            "measurement_details": {
                "latency": {
                    "mean_ms": 0.5,
                    "p50_ms": 0.4,
                    "p95_ms": 1.0,
                    "p99_ms": 1.5,
                },
                "process_memory": {
                    "rss_after_inference_mb": 45,
                    "rss_before_inference_mb": 44,
                    "rss_delta_mb": 1,
                },
                "allocation": {
                    "traced_peak_inference_allocation_mb": 2,
                },
                "serialization": {
                    "serialized_model_size_mb": 0.3,
                },
            },
        },
    }


class TestOptionalDependencies:
    """Test visualization dependency isolation and installation guidance."""

    def test_import_without_plotly(self):
        code = textwrap.dedent("""
            import sys
            import modeldiet
            import modeldiet.visualization

            assert "plotly" not in sys.modules
            """)

        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0, result.stderr

    # @pytest.mark.skipif(
    #     HAS_PLOTLY,
    #     reason="Exercises missing optional dependency",
    # )
    def test_missing_plotly_installation_guidance(self):
        from modeldiet.visualization import create_latency_percentile_chart

        with pytest.raises(ImportError, match=r"modeldiet\[viz\]"):
            create_latency_percentile_chart({})


# @pytest.mark.skipif(
#     not HAS_PLOTLY,
#     reason="Requires optional modeldiet[viz] extra",
# )
class TestLatencyCharts:
    """Test latency percentile and distribution charts."""

    def test_latency_percentiles(self):
        from modeldiet.visualization import create_latency_percentile_chart

        results = {
            "A": _profile("A", 1.2, 2.5, 4.0),
            "B": _profile("B", 0.8, 2, 3),
        }

        figure = create_latency_percentile_chart(results)
        trace = figure.data[0]

        assert list(trace.x) == ["A", "B"]
        assert list(trace.y) == [1.2, 0.8]
        assert trace.name == "P50"
        assert "Latency (ms)" in str(figure.layout.yaxis.title.text)

    def test_distribution_with_reported_percentiles(self):
        from modeldiet.visualization import create_latency_distribution_chart

        results = {
            "A": _profile("A", 1, 2, 3),
        }

        figure = create_latency_distribution_chart(results)
        trace = figure.data[0]

        assert list(trace.x) == [1, 2, 3]
        assert trace.name == "Reported percentiles · A"

        assert any(
            "reported percentiles only" in annotation.text
            for annotation in figure.layout.annotations
        )

    def test_distribution_with_raw_samples(self):
        from modeldiet.visualization import create_latency_distribution_chart

        results = {
            "A": {
                "latency_observations_ms": [3, 1, 2],
            },
        }

        figure = create_latency_distribution_chart(results)

        assert list(figure.data[0].x) == [1, 2, 3]

    def test_single_model(self):
        from modeldiet.visualization import create_latency_percentile_chart

        results = {
            "Solo": _profile("Solo", 1, 2, 3),
        }

        figure = create_latency_percentile_chart(results)

        assert list(figure.data[0].x) == ["Solo"]

    def test_empty_results(self):
        from modeldiet.visualization import create_latency_percentile_chart

        figure = create_latency_percentile_chart({})

        assert "No model results" in figure.layout.annotations[0].text


# @pytest.mark.skipif(
#     not HAS_PLOTLY,
#     reason="Requires optional modeldiet[viz] extra",
# )
class TestMemoryCharts:
    """Test process memory and Python allocation charts."""

    def test_memory_measurements_remain_separate(self):
        from modeldiet.visualization import (
            create_python_memory_chart,
            create_rss_comparison_chart,
        )

        results = {
            "A": _profile("A", 1, 2, 3),
        }

        rss_figure = create_rss_comparison_chart(results)
        allocation_figure = create_python_memory_chart(results)

        expected_traces = [
            "Before inference",
            "After inference",
            "RSS change",
        ]

        assert [trace.name for trace in rss_figure.data] == expected_traces
        assert list(rss_figure.data[0].x) == ["A"]
        assert list(allocation_figure.data[0].y) == [1.0]


# @pytest.mark.skipif(
#     not HAS_PLOTLY,
#     reason="Requires optional modeldiet[viz] extra",
# )
class TestHTMLReport:
    """Test HTML report generation and JSON exports."""

    def test_html_report(self, tmp_path):
        from modeldiet.visualization import write_html_report

        results = {
            "Solo": _profile("Solo", 1, 2, 3),
        }

        report_path = write_html_report(
            results,
            tmp_path / "report.html",
            include_json=True,
        )

        content = report_path.read_text(encoding="utf-8")

        # Report navigation and layout.
        assert 'role="tablist"' in content
        assert ">Latency</button>" in content
        assert 'id="panel-memory"' in content
        assert 'id="panel-tradeoffs"' in content
        assert "Model details" in content
        assert 'class="detail-toggle"' in content
        assert 'id="single-model"' in content
        assert 'value="compare"' in content
        assert 'id="tab-metrics"' in content

        # Metric cards and embedded charts.
        assert content.count('class="metric-card"') == 11
        assert "Plotly.newPlot" in content
        assert 'src="https://cdn.plot.ly' not in content

        # Environment metadata.
        assert "python version" in content.lower()

        # JSON export.
        json_path = tmp_path / "results.json"
        exported_results = json.loads(json_path.read_text(encoding="utf-8"))

        assert exported_results["Solo"]["model_class"] == "Solo"


# @pytest.mark.skipif(
#     not HAS_PLOTLY,
#     reason="Requires optional modeldiet[viz] extra",
# )
class TestModelDietVisualizer:
    """Test the public visualization interface."""

    @pytest.fixture
    def visualizer(self, comparison_results):
        from modeldiet.visualization import ModelDietVisualizer

        return ModelDietVisualizer(
            comparison_results,
            theme="dark",
        )

    def test_model_and_percentile_selection(self, visualizer):
        figure = visualizer.plot_latency_comparison(
            models=["A"],
            percentiles=["p99_ms"],
        )

        assert figure.data[0].x == ("A",)

    def test_dark_theme(self, visualizer):
        figure = visualizer.plot_mean_latency()

        assert figure.layout.paper_bgcolor == "#111827"

    def test_model_comparison(self, visualizer):
        figure = visualizer.compare_models("A", "B")

        assert figure.data

    def test_normalized_comparison(self, visualizer):
        figure = visualizer.plot_normalized_comparison(
            ["p99_ms"],
            baseline="A",
        )

        assert list(figure.data[0].y) == [100, 75]

    def test_report_preserves_theme(self, visualizer, tmp_path):
        report_path = visualizer.generate_report(tmp_path / "dark.html")

        content = report_path.read_text(encoding="utf-8")

        assert "#111827" in content

    def test_load_results_from_file(self, comparison_results, tmp_path):
        from modeldiet.visualization import ModelDietVisualizer

        source_path = tmp_path / "single.json"

        result = {
            "model": "Solo",
            **comparison_results["A"],
        }

        source_path.write_text(
            json.dumps(result),
            encoding="utf-8",
        )

        visualizer = ModelDietVisualizer.from_file(source_path)

        assert list(visualizer.results) == ["Solo"]
