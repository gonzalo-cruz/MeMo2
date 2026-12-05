"""CLI smoke tests for memo2 commands."""

from __future__ import annotations

from pathlib import Path

import mlflow
import pytest
from typer.testing import CliRunner

from memo2.cli import app
from memo2.executive.client import CachedGeminiClient, LLMCallResult
from memo2.schemas import ABSTENTION_TOKEN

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


def test_cli_check_contamination_and_slm_log_to_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both check-contamination and check-slm-contamination run and log to MLflow."""
    bundle_dir = tmp_path / "bench"
    build_res = runner.invoke(
        app,
        ["build-bench", "--config", str(CONFIG_PATH), "--output-dir", str(bundle_dir)],
    )
    assert build_res.exit_code == 0, build_res.stdout

    monkeypatch.chdir(tmp_path)
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("MEMO2_CACHE_DB", str(tmp_path / "llm_cache.sqlite"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)

    def fake_generate(
        self: CachedGeminiClient,
        user_prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        model: str | None = None,
    ) -> LLMCallResult:
        return LLMCallResult(
            text=ABSTENTION_TOKEN,
            model=model or self.model,
            prompt_tokens=15,
            completion_tokens=3,
            latency_ms=1.0,
            cache_hit=False,
        )

    monkeypatch.setattr(CachedGeminiClient, "generate", fake_generate)
    exec_res = runner.invoke(
        app,
        [
            "check-contamination",
            str(bundle_dir),
            "--limit",
            "10",
            "--experiment-name",
            "cli-test-eval",
        ],
    )
    assert exec_res.exit_code == 0, exec_res.stdout
    assert "PASSED" in exec_res.stdout
    assert "Evaluated: 10" in exec_res.stdout

    def fake_factory(
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        dtype: str = "auto",
        max_new_tokens: int = 64,
        device_map: str = "auto",
    ) -> object:
        def _gen(system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
            return ABSTENTION_TOKEN, 20, 3

        return _gen

    monkeypatch.setattr("memo2.cli.make_hf_slm_generator", fake_factory)
    slm_res = runner.invoke(
        app,
        [
            "check-slm-contamination",
            str(bundle_dir),
            "--limit",
            "10",
            "--dtype",
            "fp16",
            "--experiment-name",
            "cli-test-eval",
        ],
    )
    assert slm_res.exit_code == 0, slm_res.stdout
    assert "PASSED" in slm_res.stdout
    assert "Evaluated: 10" in slm_res.stdout

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("cli-test-eval")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 2
    assert {r.data.params["backend"] for r in runs} == {
        "zero_memory_executive",
        "base_slm",
    }


def test_cli_contamination_empty_or_missing_qas_exits_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty or missing qas_test.jsonl exits with code 1 and clean message."""
    missing_dir = tmp_path / "missing_bundle"
    missing_dir.mkdir()
    res_missing = runner.invoke(app, ["check-slm-contamination", str(missing_dir)])
    assert res_missing.exit_code == 1
    assert "Missing qas_test.jsonl" in res_missing.stdout

    empty_dir = tmp_path / "empty_bundle"
    empty_dir.mkdir()
    (empty_dir / "qas_test.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    res_empty = runner.invoke(app, ["check-contamination", str(empty_dir)])
    assert res_empty.exit_code == 1
    assert "No Retain-Test QAs" in res_empty.stdout
