"""CLI smoke tests for memo2 commands."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from memo2.cli import app

runner = CliRunner()
CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "benchmark_v1.yaml"


def test_cli_help_and_version() -> None:
    """memo2 --help and memo2 version exit cleanly."""
    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    assert "build-bench" in help_res.stdout

    ver_res = runner.invoke(app, ["version"])
    assert ver_res.exit_code == 0
    assert "memo2 0.1.0" in ver_res.stdout


def test_cli_build_and_inspect_bench(tmp_path: Path) -> None:
    """build-bench followed by inspect-bench runs cleanly and passes invariant audit."""
    out_dir = tmp_path / "bench"
    build_res = runner.invoke(
        app,
        ["build-bench", "--config", str(CONFIG_PATH), "--output-dir", str(out_dir)],
    )
    assert build_res.exit_code == 0, build_res.stdout
    assert (out_dir / "metadata.json").exists()
    assert (out_dir / "docs_t0.jsonl").exists()
    assert (out_dir / "docs_t1.jsonl").exists()
    assert (out_dir / "qas_cal.jsonl").exists()
    assert (out_dir / "qas_test.jsonl").exists()

    inspect_res = runner.invoke(app, ["inspect-bench", str(out_dir)])
    assert inspect_res.exit_code == 0, inspect_res.stdout
    assert "PASSED" in inspect_res.stdout
