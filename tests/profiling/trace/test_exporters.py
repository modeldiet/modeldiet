
import csv
import json

import pytest

from modeldiet.profiling.trace.events import TraceEvent
from modeldiet.profiling.trace.result import TraceResult
from modeldiet.profiling.trace.exporters import TraceExporter


@pytest.fixture
def result():
    events = [
        TraceEvent(
            event_id=1,
            parent_id=None,
            event_type="function",
            name="driver",
            filename="example.py",
            lineno=1,
            module="example",
            start_time=1.0,
            end_time=1.1,
            thread_id=123,
        ),
        TraceEvent(
            event_id=2,
            parent_id=1,
            event_type="function",
            name="preprocess",
            filename="example.py",
            lineno=5,
            module="example",
            start_time=1.01,
            end_time=1.05,
            thread_id=123,
        ),
    ]

    return TraceResult(events)


def test_json_export(result, tmp_path):
    path = tmp_path / "trace.json"

    result.export(path)

    assert path.exists()

    data = json.loads(path.read_text())

    assert data["schema_version"] == "1.0"
    assert len(data["events"]) == 2


def test_chrome_trace_export(result, tmp_path):
    path = tmp_path / "trace.json"

    result.export(path, format="chrome")

    data = json.loads(path.read_text())

    assert "traceEvents" in data
    assert len(data["traceEvents"]) == 2

    event = data["traceEvents"][0]

    assert event["ph"] == "X"
    assert event["name"] == "driver"


def test_csv_export(result, tmp_path):
    path = tmp_path / "trace.csv"

    result.export(path, format="csv")

    assert path.exists()

    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2

    names = {row["function_name"] for row in rows}

    assert "driver" in names
    assert "preprocess" in names


def test_unsupported_format(result, tmp_path):
    with pytest.raises(ValueError):
        result.export(
            tmp_path / "trace.xyz",
            format="xyz",
        )


def test_format_inference(result, tmp_path):
    path = tmp_path / "trace.csv"

    result.export(path)

    assert path.exists()


def test_creates_parent_directories(result, tmp_path):
    path = tmp_path / "nested" / "folder" / "trace.json"

    result.export(path)

    assert path.exists()
