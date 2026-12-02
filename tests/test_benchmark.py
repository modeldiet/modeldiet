"""Tests for benchmark execution and backward compatibility."""

import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from modeldiet.benchmark import runner
from modeldiet.profiling import benchmark


@pytest.fixture
def mock_benchmark_run(monkeypatch):
    """Mock successful benchmark subprocess execution."""

    def successful_run(command, **kwargs):
        output_index = command.index("--output") + 1
        output_path = Path(command[output_index])

        output_path.write_text(
            json.dumps({"training_time": 1.0}),
            encoding="utf-8",
        )

        return CompletedProcess(
            args=command,
            returncode=0,
            stdout="run complete",
            stderr="",
        )

    monkeypatch.setattr(runner.subprocess, "run", successful_run)


class TestBenchmarkRunner:
    """Test benchmark execution and output directory handling."""

    def test_configured_output_directory(self, tmp_path, mock_benchmark_run):
        output_dir = tmp_path / "benchmark-results"

        runner.run_repeated_benchmark(
            "lr",
            repetitions=1,
            output_dir=output_dir,
        )

        raw_path = output_dir / "raw_runs" / "lr_run_1.json"
        summary_path = output_dir / "summaries" / "lr_summary.json"

        assert raw_path.is_file()
        assert summary_path.is_file()

    def test_default_output_directory(self, tmp_path, monkeypatch, mock_benchmark_run):
        monkeypatch.chdir(tmp_path)

        runner.run_repeated_benchmark("lr", repetitions=1)

        output_dir = tmp_path / "results"
        raw_path = output_dir / "raw_runs" / "lr_run_1.json"
        summary_path = output_dir / "summaries" / "lr_summary.json"

        assert raw_path.is_file()
        assert summary_path.is_file()

    def test_legacy_import_compatibility(self):
        assert benchmark.run_repeated_benchmark is runner.run_repeated_benchmark
