"""Exercise stable result exports and loading."""

import json
import math

import pytest

from modeldiet import ProfileResult, RepeatedProfileResult


@pytest.fixture
def result():
    return ProfileResult(
        "calculate",
        "function",
        measurements={"latency": {"mean_ms": 0.3, "execution_count": 4}},
        configuration={"execution_mode": "function_invocation"},
        errors={"memory": {"exception_type": "OSError", "message": "read failed"}},
    )


class TestProfileResult:
    def test_construction_and_detached_mapping(self, result):
        assert result.latency["mean_ms"] == 0.3
        assert result.memory is None
        data = result.to_dict()
        assert data["schema_version"] == 2
        assert data["environment"] is None
        data["measurements"]["latency"]["mean_ms"] = 20
        assert result.latency["mean_ms"] == 0.3

    def test_json_and_markdown_exports_and_summary(self, result, tmp_path, capsys):
        json_path = tmp_path / "result.json"
        markdown_path = tmp_path / "result.md"
        result.to_json(json_path)
        result.to_markdown(markdown_path)
        result.summary()
        assert json.loads(json_path.read_text()) == result.to_dict()
        assert ProfileResult.from_json(json_path) == result
        assert ProfileResult.from_dict(result.to_dict()) == result
        assert "# ModelDiet profile" in markdown_path.read_text()
        assert "read failed" in markdown_path.read_text()
        assert "latency: mean_ms=0.3" in capsys.readouterr().out

    def test_missing_measurements_and_nonfinite_values(self, tmp_path, capsys):
        result = ProfileResult(
            "calculate",
            "function",
            {"latency": {"mean_ms": math.inf, "p95_ms": math.nan}},
            {"custom": (1, -math.inf, {"number": math.nan})},
        )
        target = tmp_path / "result.json"
        result.to_json(target)
        loaded = ProfileResult.from_json(target)
        assert loaded.latency == {"mean_ms": None, "p95_ms": None}
        assert loaded.configuration["custom"] == [1, None, {"number": None}]
        assert loaded.environment is loaded.memory is None
        result.summary()
        assert "mean_ms=unavailable" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "patch, message",
        [
            ({"schema_version": 1}, "schema version"),
            ({"schema_version": 2.0}, "schema version"),
            ({"workload_name": ""}, "workload_name"),
            ({"workload_type": 45}, "workload_type"),
            ({"measurements": []}, "measurements"),
            ({"measurements": {"latency": []}}, "Measurement"),
            ({"configuration": []}, "configuration"),
            ({"errors": {"latency": {}}}, "exception_type"),
            ({"environment": 2}, "environment"),
        ],
    )
    def test_invalid_schema(self, result, patch, message):
        with pytest.raises(ValueError, match=message):
            ProfileResult.from_dict(result.to_dict() | patch)

    @pytest.mark.parametrize(
        "payload, message", [("[]", "must be an object"), ("{", "Could not load")]
    )
    def test_invalid_json_file(self, tmp_path, payload, message):
        path = tmp_path / "invalid.json"
        path.write_text(payload)
        with pytest.raises(ValueError, match=message):
            ProfileResult.from_json(path)


class TestRepeatedProfileResult:
    @pytest.mark.parametrize(
        "patch, message",
        [
            ({"schema_version": 1}, "schema version"),
            ({"result_type": "unknown"}, "result_type"),
            ({"runs": [{"repetition_index": 2}]}, "Invalid repeated run"),
            ({"summary": {"latency.mean_ms": {"n": 2}}}, "Invalid aggregate"),
        ],
    )
    def test_invalid_repeated_schema(self, patch, message):
        payload = {
            "schema_version": 2,
            "result_type": "modeldiet.repeated_profile",
            "repetitions_requested": 1,
            "runs": [],
            "summary": {},
        }
        with pytest.raises(ValueError, match=message):
            RepeatedProfileResult.from_dict(payload | patch)
