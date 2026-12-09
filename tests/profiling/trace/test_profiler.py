
import pytest

from modeldiet.profiling.trace import TraceProfiler


def test_basic_profiling():
    profiler = TraceProfiler()

    def driver():
        return 42

    with profiler.trace():
        result = driver()

    assert result == 42
    assert profiler.is_completed

    trace_result = profiler.results()

    assert trace_result.total_calls >= 1


def test_nested_calls():
    profiler = TraceProfiler()

    def child():
        return 10

    def parent():
        return child()

    with profiler.trace():
        parent()

    tree = profiler.results().get_call_tree()

    assert len(tree.find_by_name("parent")) == 1
    assert len(tree.find_by_name("child")) == 1


def test_exception_handling():
    profiler = TraceProfiler()

    def driver():
        raise ValueError("Test exception")

    with pytest.raises(ValueError):
        with profiler.trace():
            driver()

    assert profiler.is_completed
    assert profiler.results().total_calls >= 1


def test_results_before_profiling():
    profiler = TraceProfiler()

    with pytest.raises(RuntimeError):
        profiler.results()


def test_start_twice():
    profiler = TraceProfiler()

    profiler.start()

    with pytest.raises(RuntimeError):
        profiler.start()

    profiler.stop()


def test_stop_without_start():
    profiler = TraceProfiler()

    with pytest.raises(RuntimeError):
        profiler.stop()


def test_reset():
    profiler = TraceProfiler()

    with profiler.trace():
        pass

    profiler.reset()

    assert not profiler.is_running
    assert not profiler.is_completed


def test_reuse_after_reset():
    profiler = TraceProfiler()

    with profiler.trace():
        pass

    profiler.reset()

    with profiler.trace():
        value = 10

    assert value == 10
    assert profiler.results().total_calls >= 1


def test_context_manager_interface():
    with TraceProfiler() as profiler:
        value = 42

    assert value == 42
    assert profiler.is_completed
