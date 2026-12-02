"""Tests for optional dependencies and benchmark model creation."""

import os
import subprocess
import sys
import textwrap

import pytest


def _run_isolated(code, tmp_path):
    """Execute Python code in an isolated subprocess."""
    command = [sys.executable, "-c", textwrap.dedent(code)]

    result = subprocess.run(
        command,
        cwd=tmp_path,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


class TestOptionalDependencies:
    """Test that imports do not load unnecessary ML dependencies."""

    def test_modeldiet_import(self, tmp_path):
        _run_isolated(
            """
            import sys
            import modeldiet

            assert callable(modeldiet.profile)
            assert "sklearn" not in sys.modules
            assert "xgboost" not in sys.modules
            """,
            tmp_path,
        )

    def test_isolated_runner_import(self, tmp_path):
        _run_isolated(
            """
            import sys
            import modeldiet.profiling.isolated_runner

            assert "xgboost" not in sys.modules
            """,
            tmp_path,
        )

    def test_benchmark_package_import(self, tmp_path):
        _run_isolated(
            """
            import sys
            import modeldiet.benchmark
            import modeldiet.benchmark.runner

            assert callable(modeldiet.benchmark.run_repeated_benchmark)
            assert "sklearn" not in sys.modules
            assert "xgboost" not in sys.modules
            """,
            tmp_path,
        )


class TestModelCreation:
    """Test benchmark model creation and dependency handling."""

    @pytest.mark.parametrize(
        "model_name, expected_module",
        [
            ("lr", "sklearn.linear_model._logistic"),
            ("rf", "sklearn.ensemble._forest"),
        ],
    )
    def test_model_creation_without_xgboost(
        self, model_name, expected_module, tmp_path
    ):
        _run_isolated(
            f"""
            import importlib.abc
            import sys

            class RejectXGBoost(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname == "xgboost" or fullname.startswith("xgboost."):
                        raise AssertionError(
                            "unexpected XGBoost import: " + fullname
                        )

            sys.meta_path.insert(0, RejectXGBoost())

            from modeldiet.benchmark.worker import create_model

            model = create_model({model_name!r})

            assert model.__class__.__module__ == {expected_module!r}
            assert "modeldiet.benchmark.models.lr" not in sys.modules
            assert "modeldiet.benchmark.models.rf" not in sys.modules
            assert "modeldiet.benchmark.models.xgb" not in sys.modules
            """,
            tmp_path,
        )

    def test_xgboost_model_creation(self):
        pytest.importorskip("xgboost")

        from modeldiet.benchmark.worker import create_model

        model = create_model("xgb")

        assert model.__class__.__name__ == "XGBClassifier"

    def test_missing_xgboost_dependency(self, tmp_path):
        _run_isolated(
            """
            import importlib.abc
            import sys

            import pytest

            class MissingXGBoost(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname == "xgboost":
                        raise ModuleNotFoundError(
                            "No module named 'xgboost'",
                            name="xgboost",
                        )

            sys.meta_path.insert(0, MissingXGBoost())

            from modeldiet.benchmark.worker import create_model

            with pytest.raises(ImportError) as exc_info:
                create_model("xgb")

            error = exc_info.value

            assert "modeldiet[benchmark-xgboost]" in str(error)
            assert isinstance(error.__cause__, ModuleNotFoundError)
            assert error.__cause__.name == "xgboost"
            """,
            tmp_path,
        )

    def test_unrelated_xgboost_import_error(self, tmp_path):
        _run_isolated(
            """
            import importlib.abc
            import sys

            import pytest

            class BrokenXGBoost(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname == "xgboost":
                        raise ImportError("broken XGBoost installation")

            sys.meta_path.insert(0, BrokenXGBoost())

            from modeldiet.benchmark.worker import create_model

            with pytest.raises(ImportError) as exc_info:
                create_model("xgb")

            error_message = str(exc_info.value)

            assert error_message == "broken XGBoost installation"
            assert "benchmark-xgboost" not in error_message
            """,
            tmp_path,
        )

    def test_unsupported_model_name(self):
        from modeldiet.benchmark.worker import create_model

        with pytest.raises(
            ValueError,
            match="Unsupported model: unsupported",
        ):
            create_model("unsupported")
