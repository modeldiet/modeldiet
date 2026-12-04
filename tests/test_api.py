"""Exercise the public API and its measurement selection."""

import math
import subprocess
import sys

import pytest

import modeldiet
from modeldiet import (
    ProfileResult,
    RepeatedProfileResult,
    RepeatedProfilingError,
    profile,
    profile_callable,
    profile_function,
    profile_model,
    profile_repeated,
)
from modeldiet.profiling import BaseMeasurement, LatencyMeasurement, Profiler
from modeldiet.workloads import BaseWorkload, FunctionWorkload


class Echo:
    def __init__(self):
        self.calls = []

    def predict(self, data):
        self.calls.append(data)
        return data


@pytest.fixture
def estimator():
    return Echo()


class ReadValue(BaseMeasurement):
    def measure(self, workload):
        return {"value": workload.execute()}


class TestPublicAPI:
    def test_imports(self):
        expected = {
            item.__name__
            for item in (
                ProfileResult,
                RepeatedProfileResult,
                RepeatedProfilingError,
                profile,
                profile_callable,
                profile_function,
                profile_model,
                profile_repeated,
            )
        }
        assert set(modeldiet.__all__) == expected

    def test_core_import_leaves_optional_dependencies_unloaded(self):
        code = """
import sys
import modeldiet
assert not {"numpy", "pandas", "sklearn", "xgboost", "plotly"} & sys.modules.keys()
"""
        subprocess.run([sys.executable, "-c", code], check=True)

    @pytest.mark.parametrize("entry_point", [profile, profile_model])
    def test_default_profiles_first_row_warmup_and_single_row_calls(
        self, entry_point, estimator
    ):
        result = entry_point(estimator, [[1], [2]])
        assert estimator.calls == [[[1]], [[1]], [[2]]]
        assert result.workload_name == "Echo"
        assert result.workload_type == "estimator"
        assert result.configuration["execution_mode"] == "single_sample"
        assert result.configuration["sample_count"] == 2
        assert result.latency["execution_count"] == 2
        assert result.memory is result.environment is None

    def test_direct_call_once_by_default(self):
        calls = []
        result = profile_callable(calls.append, args=(5,))
        assert calls == [5]
        assert result.workload_type == "function"
        assert result.latency["execution_count"] == 1

    @pytest.mark.parametrize(
        "settings",
        [{"warmup": 1}, {"repetitions": 2}, {"metrics": ("latency", "memory")}],
    )
    def test_repeated_function_runs_require_consent(self, settings):
        with pytest.raises(ValueError, match="allow_repeat=True"):
            profile_callable(lambda: None, **settings)

    @pytest.mark.parametrize(
        "metrics", [[], "latency", ["unknown"], ["latency", "latency"]]
    )
    def test_invalid_metrics(self, metrics):
        with pytest.raises(ValueError, match="metrics"):
            profile_callable(lambda: None, metrics=metrics)

    def test_explicit_latency_and_memory_passes(self):
        calls = []
        result = profile_callable(
            calls.append,
            args=("one",),
            metrics=["latency", "memory"],
            warmup=1,
            repetitions=3,
            allow_repeat=True,
        )
        assert calls == ["one"] * 5
        assert result.latency["execution_count"] == 3
        assert "python_peak_mib" in result.memory
        assert "rss_peak_mib" in result.memory

    def test_model_batch_repetitions_and_memory_pass(self, estimator):
        result = profile_model(
            estimator,
            [[1], [2], [3]],
            batch_size=2,
            repetitions=2,
            metrics=["latency", "process_rss"],
            include_environment=True,
        )
        assert estimator.calls == [[[1], [2]], *([[[1], [2]], [[3]]] * 3)]
        assert result.latency["execution_count"] == 4
        assert "python_peak_mib" not in result.memory
        assert result.configuration["execution_mode"] == "batch_call"
        assert result.environment["python_version"]
        assert result.environment["total_ram_gib"] > 0
        assert "OMP_NUM_THREADS" in result.environment["thread_environment"]

    def test_traced_function_only_runs_once(self):
        calls = []
        result = profile_callable(
            calls.append,
            kwargs={"unused": 1},
            metrics=["python_traced_allocation"],
            on_error="record",
        )
        assert calls == []
        assert result.latency is result.memory is None
        assert (
            result.errors["python_traced_allocation"]["exception_type"] == "TypeError"
        )

        result = profile_callable(
            lambda *, item: calls.append(item),
            kwargs={"item": 1},
            metrics=["python_traced_allocation"],
        )
        assert calls == [1]
        assert result.latency is None
        assert set(result.memory) == {"python_peak_mib"}

    @pytest.mark.parametrize(
        "measurements", [[], [object()], [LatencyMeasurement()] * 2]
    )
    def test_invalid_custom_strategies(self, estimator, measurements):
        with pytest.raises((TypeError, ValueError), match="measurement"):
            profile(estimator, [[1]], measurements=measurements)

    def test_model_custom_strategy(self, estimator):
        result = profile(estimator, [[1], [2]], measurements=[ReadValue()])
        assert result.measurements == {"ReadValue": {"value": [[1], [2]]}}
        assert result.latency is None

    def test_custom_workload(self):
        class CustomWorkload(BaseWorkload):
            def execute(self):
                return 17

        result = Profiler(CustomWorkload(), [ReadValue()]).run()
        assert result.workload_type == "custom"
        assert result.measurements["ReadValue"] == {"value": 17}
        with pytest.raises(TypeError, match="BaseWorkload"):
            Profiler(object(), [ReadValue()])

    def test_recorded_error_does_not_stop_other_strategy(self):
        class Broken(BaseMeasurement):
            name = "broken"

            def measure(self, workload):
                raise LookupError("missing")

        workload = FunctionWorkload(lambda: "ok")
        strategies = [Broken(), ReadValue()]
        with pytest.raises(LookupError, match="missing"):
            Profiler(workload, strategies).run()
        result = Profiler(workload, strategies, on_error="record").run()
        assert result.errors == {
            "broken": {"exception_type": "LookupError", "message": "missing"}
        }
        assert result.measurements == {"ReadValue": {"value": "ok"}}
        with pytest.raises(ValueError, match="on_error"):
            Profiler(workload, strategies, on_error="ignore")

    def test_environment_errors_and_metadata(self, monkeypatch):
        from modeldiet.profiling import profiler

        monkeypatch.setenv("OMP_NUM_THREADS", "17")
        result = profile_callable(lambda: None, include_environment=True)
        assert result.environment["thread_environment"]["OMP_NUM_THREADS"] == "17"
        assert result.environment["library_versions"]["psutil"]

        def unavailable():
            raise OSError("CPU data unavailable")

        monkeypatch.setattr(profiler, "collect_environment", unavailable)
        with pytest.raises(OSError, match="CPU data unavailable"):
            profile_callable(lambda: None, include_environment=True)
        result = profile_callable(
            lambda: None, include_environment=True, on_error="record"
        )
        assert result.environment is None
        assert result.errors["environment"]["exception_type"] == "OSError"


class TestRepeatedProfiling:
    def test_counts_statistics_and_exports(self, estimator, tmp_path):
        result = profile_repeated(
            estimator,
            [[1], [2]],
            repetitions=2,
            include_environment=True,
            isolate_process=False,
            experiment_name="experiment",
        )
        assert len(estimator.calls) == 6
        assert result.failed_runs == ()
        assert result.repetitions_attempted == result.repetitions_completed == 2
        assert result.environment["platform"]
        assert result.summary["latency.execution_count"].mean == 2
        assert result.summary["latency.execution_count"].n == 2
        assert result.summary["latency.execution_count"].std_dev == 0
        assert result.runs[0].result.latency is not None
        assert result.to_dict()["experiment_name"] == "experiment"
        json_path, markdown_path = tmp_path / "data.json", tmp_path / "data.md"
        result.to_json(json_path)
        result.to_markdown(markdown_path)
        assert RepeatedProfileResult.from_json(json_path) == result
        assert '"result_type": "modeldiet.repeated_profile"' in json_path.read_text()
        assert "Completed runs: 2/2" in markdown_path.read_text()

    def test_failed_attempts_retained(self, estimator, tmp_path):
        class FailOnce(BaseMeasurement):
            def measure(self, workload):
                if not estimator.calls:
                    workload.execute()
                    raise RuntimeError("first")
                return {"zero": 0, "bad": math.nan, "flag": True}

        with pytest.raises(
            RepeatedProfilingError, match="RuntimeError: first"
        ) as raised:
            profile_repeated(estimator, [[1]], repetitions=2, measurements=[FailOnce()])
        result = raised.value.result
        assert result.repetitions_attempted == 2
        assert result.repetitions_completed == 1
        assert result.failed_runs[0].result.errors["FailOnce"]["message"] == "first"
        assert set(result.summary) == {"FailOnce.zero"}
        assert result.summary["FailOnce.zero"].coefficient_of_variation is None
        loaded = RepeatedProfileResult.from_dict(result.to_dict())
        assert loaded.to_dict() == result.to_dict()
        assert loaded.runs[1].result.measurements["FailOnce"]["bad"] is None
        path = tmp_path / "run.md"
        result.to_markdown(path)
        assert "Run 1 failed" in path.read_text()

        estimator.calls.clear()
        result = profile_repeated(
            estimator,
            [[1]],
            repetitions=1,
            measurements=[FailOnce()],
            on_error="record",
        )
        assert result.repetitions_completed == 0

    @pytest.mark.parametrize(
        "options, message",
        [
            ({"repetitions": True}, "repetitions"),
            ({"isolate_process": True}, "external runner"),
            ({"worker_timeout_s": 10}, "external runner"),
            ({"on_error": "ignore"}, "on_error"),
            ({"experiment_name": " "}, "experiment_name"),
        ],
    )
    def test_invalid_configuration(self, estimator, options, message):
        with pytest.raises(ValueError, match=message):
            profile_repeated(estimator, [[1]], **options)
