"""Validate CLI loading, arguments, output and return codes."""

import sys

import pytest

from modeldiet import ProfileResult
from modeldiet.cli import main


@pytest.fixture
def script(tmp_path):
    path = tmp_path / "script.py"
    path.write_text(
        """
from dataclasses import dataclass

@dataclass
class Estimator:
    def predict(self, X):
        return X

def calculate(number, /, *, factor):
    assert number * factor == 12
    return number * factor

def create_workload():
    return Estimator(), [[1], [2]]

def bad_factory():
    return 1

not_callable = 0
""",
        encoding="utf-8",
    )
    return str(path)


class TestFunctionCLI:
    def test_function_arguments_and_export(self, script, tmp_path, capsys):
        target = tmp_path / "result.json"
        original_path = sys.path[:]
        assert (
            main(
                [
                    "profile",
                    "function",
                    script,
                    "calculate",
                    "--args",
                    "[3]",
                    "--kwargs",
                    '{"factor": 4}',
                    "--export",
                    str(target),
                ]
            )
            == 0
        )
        assert sys.path == original_path
        assert not any(name.startswith("_modeldiet_script_") for name in sys.modules)
        assert "calculate (function)" in capsys.readouterr().out
        assert ProfileResult.from_json(target).latency["execution_count"] == 1

    @pytest.mark.parametrize(
        "name, options, expected",
        [
            ("no_such_function", [], "missing or not callable"),
            ("not_callable", [], "missing or not callable"),
            ("calculate()", [], "Invalid Python callable name"),
            ("calculate", ["--args", "["], "valid JSON"),
            ("calculate", ["--args", "[NaN]"], "valid JSON"),
            ("calculate", ["--args", "{}"], "JSON array"),
            ("calculate", ["--kwargs", "[]"], "JSON object"),
            ("calculate", [], "required positional argument"),
        ],
    )
    def test_bad_callable_or_arguments(self, script, capsys, name, options, expected):
        assert main(["profile", "function", script, name, *options]) == 1
        assert expected in capsys.readouterr().err

    def test_missing_file(self, tmp_path, capsys):
        assert (
            main(["profile", "function", str(tmp_path / "absent.py"), "calculate"]) == 1
        )
        assert "existing local .py" in capsys.readouterr().err

    def test_invalid_cli_syntax(self, capsys):
        with pytest.raises(SystemExit) as raised:
            main(["profile", "function"])
        assert raised.value.code == 2
        assert "required" in capsys.readouterr().err


class TestModelCLI:
    def test_model_factory(self, script, capsys):
        assert (
            main(["profile", "model", script, "create_workload", "--batch-size", "2"])
            == 0
        )
        assert "batch_call" in capsys.readouterr().out

    def test_invalid_model_contract(self, script, capsys):
        assert main(["profile", "model", script, "bad_factory"]) == 1
        assert "factory must return a tuple" in capsys.readouterr().err
