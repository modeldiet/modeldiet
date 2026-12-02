"""Tests for the public API and backward compatibility."""

import os
import pickle
import subprocess
import sys
import textwrap
import warnings


class TestPublicAPI:
    """Test supported public imports and exported names."""

    def test_root_imports(self):
        import modeldiet
        from modeldiet import (
            ProfileResult,
            RepeatedProfileResult,
            RepeatedProfilingError,
            profile,
            profile_repeated,
        )

        expected_exports = [
            "profile",
            "profile_repeated",
            "RepeatedProfilingError",
            "ProfileResult",
            "RepeatedProfileResult",
        ]

        assert callable(profile)
        assert callable(profile_repeated)
        assert ProfileResult is modeldiet.ProfileResult
        assert RepeatedProfileResult is modeldiet.RepeatedProfileResult
        assert RepeatedProfilingError is modeldiet.RepeatedProfilingError
        assert modeldiet.__all__ == expected_exports

    def test_measurement_imports(self):
        import modeldiet.profiling as profiling
        from modeldiet.profiling import (
            BaseMeasurement,
            BatchInferenceMeasurement,
            LatencyMeasurement,
            PeakRSSMeasurement,
            ProcessRSSMeasurement,
            SerializationMeasurement,
            TracedAllocationMeasurement,
        )

        expected_exports = [
            "BaseMeasurement",
            "BatchInferenceMeasurement",
            "LatencyMeasurement",
            "PeakRSSMeasurement",
            "ProcessRSSMeasurement",
            "SerializationMeasurement",
            "TracedAllocationMeasurement",
        ]

        measurement_classes = [
            LatencyMeasurement,
            BatchInferenceMeasurement,
            ProcessRSSMeasurement,
            PeakRSSMeasurement,
            SerializationMeasurement,
            TracedAllocationMeasurement,
        ]

        assert profiling.__all__ == expected_exports

        for measurement_class in measurement_classes:
            assert isinstance(measurement_class(), BaseMeasurement)

    def test_result_record_imports(self):
        from modeldiet.result import (
            AggregateMetricStatistics,
            MeasurementError,
            MeasurementResult,
            MetricDefinition,
            MetricValue,
            ProfileResult,
            RepeatedProfileResult,
            RepeatedRunResult,
        )

        result_classes = [
            MetricDefinition,
            MetricValue,
            MeasurementError,
            MeasurementResult,
            ProfileResult,
            AggregateMetricStatistics,
            RepeatedProfileResult,
            RepeatedRunResult,
        ]

        for result_class in result_classes:
            assert isinstance(result_class, type)


class TestBackwardCompatibility:
    """Test legacy import paths and serialized model compatibility."""

    def test_legacy_benchmark_import(self):
        from modeldiet.benchmark import (
            run_repeated_benchmark as current_benchmark,
        )
        from modeldiet.profiling.benchmark import (
            run_repeated_benchmark as legacy_benchmark,
        )

        assert callable(legacy_benchmark)
        assert legacy_benchmark is current_benchmark

    def test_legacy_class_imports(self):
        from modeldiet.benchmark.model import Model as NewModel
        from modeldiet.benchmark.models.lr import (
            LogisticRegressionModel as NewLR,
        )
        from modeldiet.benchmark.models.rf import (
            RandomForestModel as NewRF,
        )
        from modeldiet.benchmark.models.xgb import (
            XGBoostModel as NewXGB,
        )
        from modeldiet.benchmark.report import Report as NewReport
        from modeldiet.model import Model
        from modeldiet.models.lr import LogisticRegressionModel
        from modeldiet.models.rf import RandomForestModel
        from modeldiet.models.xgb import XGBoostModel
        from modeldiet.report import Report

        assert Model is NewModel
        assert LogisticRegressionModel is NewLR
        assert RandomForestModel is NewRF
        assert XGBoostModel is NewXGB
        assert Report is NewReport

    def test_legacy_pickle_path(self, monkeypatch):
        from modeldiet.benchmark.models.lr import LogisticRegressionModel

        # Serialize a model using its original legacy import path.
        with monkeypatch.context() as patch:
            patch.setattr(
                LogisticRegressionModel,
                "__module__",
                "modeldiet.models.lr",
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                legacy_pickle = pickle.dumps(LogisticRegressionModel())

        # Restore the model after resetting its module path.
        restored_model = pickle.loads(legacy_pickle)  # nosec B301

        assert type(restored_model) is LogisticRegressionModel


class TestImportDependencies:
    """Test that ordinary imports do not load optional dependencies."""

    def test_import_without_optional_ml_dependencies(self, tmp_path):
        code = textwrap.dedent("""
            import sys
            import modeldiet

            assert callable(modeldiet.profile)
            assert "sklearn" not in sys.modules
            assert "xgboost" not in sys.modules
            """)

        command = [sys.executable, "-c", code]

        result = subprocess.run(
            command,
            cwd=tmp_path,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0, (
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
