"""End-to-end profiling and export with real Python and fitted estimators."""

import subprocess
import sys
from pathlib import Path

import pytest

from modeldiet import ProfileResult, profile_callable, profile_model

pytestmark = pytest.mark.integration


class TestWorkflows:
    def test_python_function_profile_export_and_load(self, tmp_path):
        def total(n):
            return sum(value**2 for value in range(n))

        result = profile_callable(
            total, (800,), metrics=["latency", "memory"], allow_repeat=True
        )
        path = tmp_path / "profile.json"
        result.to_json(path)
        loaded = ProfileResult.from_json(path)
        assert loaded == result
        assert "total" in loaded.workload_name
        assert loaded.latency["execution_count"] == 1
        assert loaded.memory["rss_before_mib"] > 0

    @pytest.mark.parametrize("model_type", ["logistic", "forest"])
    def test_fitted_estimator(self, model_type, tmp_path):
        linear_model = pytest.importorskip("sklearn.linear_model")
        ensemble = pytest.importorskip("sklearn.ensemble")
        np = pytest.importorskip("numpy")
        X = np.array([[0, 0], [0, 1], [1, 0], [2, 0], [2, 2], [3, 1]])
        y = [0, 0, 0, 1, 1, 1]
        if model_type == "logistic":
            model = linear_model.LogisticRegression()
        else:
            model = ensemble.RandomForestClassifier(n_estimators=4, random_state=7)
        model.fit(X, y)

        single = profile_model(model, X)
        batch = profile_model(
            model,
            X,
            metrics=["latency", "memory"],
            batch_size=4,
            repetitions=2,
            include_environment=True,
        )
        assert single.latency["execution_count"] == 6
        assert batch.latency["execution_count"] == 4
        assert batch.workload_name == type(model).__name__
        assert batch.memory["rss_peak_mib"] >= batch.memory["rss_before_mib"]
        assert batch.environment["library_versions"]["scikit-learn"]
        path = tmp_path / "model.json"
        batch.to_json(path)
        assert ProfileResult.from_json(path) == batch

    def test_installed_cli_from_another_directory(self, tmp_path):
        command = Path(sys.executable).with_name("modeldiet")
        script = tmp_path / "workload.py"
        script.write_text("def calculate(n):\n    return sum(range(n))\n")
        completed = subprocess.run(
            [
                str(command),
                "profile",
                "function",
                script.name,
                "calculate",
                "--args",
                "[10000]",
                "--export",
                "result.json",
            ],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            check=True,
        )
        assert "calculate (function)" in completed.stdout
        assert (
            ProfileResult.from_json(tmp_path / "result.json").latency["execution_count"]
            == 1
        )
