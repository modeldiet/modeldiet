"""Cover callable execution and the single-invocation decorator."""

import inspect
import tracemalloc

import pytest

from modeldiet import profile_function
from modeldiet.profiling.memory import MemoryMeasurement
from modeldiet.workloads import FunctionWorkload


class TestFunctionWorkload:
    def test_binds_arguments_and_preserves_value(self):
        item = object()

        def function(value, /, *, flag):
            assert flag
            return value

        assert FunctionWorkload(function, (item,), {"flag": True}).execute() is item

    def test_bad_callable(self):
        with pytest.raises(TypeError, match="callable"):
            FunctionWorkload(42)

    def test_raises_original_exception(self):
        error = KeyError("secret")

        def fail():
            raise error

        with pytest.raises(KeyError) as raised:
            FunctionWorkload(fail).execute()
        assert raised.value is error


class TestProfileDecorator:
    def test_return_metadata_and_exactly_one_call(self, capsys):
        calls = []

        def function(value, *, doubt=False):
            """Test function documentation."""
            calls.append(doubt)
            return value

        wrapped = profile_function(function)
        value = object()
        assert wrapped(value, doubt=True) is value
        assert calls == [True]
        assert wrapped.__wrapped__ is function
        assert wrapped.__name__ == function.__name__
        assert wrapped.__doc__ == function.__doc__
        assert inspect.signature(wrapped) == inspect.signature(function)
        output = capsys.readouterr().out
        assert "memory instrumentation overhead" in output
        assert "sampled process RSS" in output

    def test_function_exception_and_cleanup(self):
        error = RuntimeError("workload failed")
        calls = []

        @profile_function
        def fail():
            calls.append(True)
            raise error

        with pytest.raises(RuntimeError) as raised:
            fail()
        assert raised.value is error
        assert calls == [True]
        assert not tracemalloc.is_tracing()

    def test_active_trace_is_preserved(self, capsys):
        calls = []
        wrapped = profile_function(calls.append)
        tracemalloc.start()
        try:
            assert wrapped(1) is None
            assert tracemalloc.is_tracing()
        finally:
            tracemalloc.stop()
        assert calls == [1]
        assert "memory unavailable" in capsys.readouterr().out

    def test_monitor_failure_after_success_preserves_value(self, monkeypatch):
        calls = []

        def fail_after_execution(self, workload):
            workload.execute()
            raise OSError("monitor failed")

        monkeypatch.setattr(MemoryMeasurement, "measure", fail_after_execution)

        @profile_function
        def perform():
            calls.append(True)
            return 42

        assert perform() == 42
        assert calls == [True]

    def test_non_callable_decorator_input(self):
        with pytest.raises(TypeError, match="callable"):
            profile_function(None)
