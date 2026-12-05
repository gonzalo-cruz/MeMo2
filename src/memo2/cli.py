"""Command-line entry point for MeMo2."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from memo2 import __version__
from memo2.config import RuntimeSettings, load_benchmark_config
from memo2.data.doc_renderer import load_qas, render_corpus, save_benchmark_bundle
from memo2.data.graph_generator import generate_world
from memo2.eval.contamination import (
    ContaminationResult,
    audit_benchmark_invariants,
    log_contamination_to_mlflow,
    make_hf_slm_generator,
    run_base_slm_contamination_check,
    run_zero_memory_contamination_check,
)
from memo2.executive.client import CachedGeminiClient
from memo2.schemas import BenchmarkMetadata, Partition, QAItem
from memo2.sync import (
    SyncBackend,
    pull_artifacts,
    push_artifacts,
    resolve_stores,
    run_sync_smoke_test,
)

app = typer.Typer(
    name="memo2",
    help="Calibrated & Mutable MeMo: benchmark, training, mutation, and conformal eval CLI.",
    no_args_is_help=True,
)
console = Console()


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command("version")
def version_cmd() -> None:
    """Print the installed memo2 version."""
    console.print(f"memo2 {__version__}")


@app.command("build-bench")
def build_bench_cmd(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to BenchmarkConfig YAML."),
    ] = Path("configs/benchmark_v1.yaml"),
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            "-o",
            help="Output directory for generated benchmark artifacts.",
        ),
    ] = Path("data/generated/bench_v1"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Generate a deterministic SynthMeMo-Bench bundle and verify invariants."""
    _configure_logging(verbose)
    bench_cfg = load_benchmark_config(config)
    world = generate_world(bench_cfg)
    snapshots = render_corpus(world, bench_cfg)
    metadata = save_benchmark_bundle(output_dir, world, snapshots, bench_cfg)
    report = audit_benchmark_invariants(output_dir)

    console.print(
        f"[bold green]Built SynthMeMo-Bench[/bold green] at [cyan]{output_dir}[/cyan] "
        f"(seed={metadata.seed}, docs_t0={metadata.num_docs_t0}, "
        f"qas_cal={metadata.num_qas_cal}, qas_test={metadata.num_qas_test})"
    )
    if not report.passed:
        for err in report.errors:
            console.print(f"[bold red]Invariant error:[/bold red] {err}")
        raise typer.Exit(code=1)
    console.print(
        f"[green]All invariants passed[/green] "
        f"(ripple_forget={report.num_ripple_forget}, ripple_update={report.num_ripple_update})."
    )


@app.command("inspect-bench")
def inspect_bench_cmd(
    bundle_dir: Annotated[
        Path,
        typer.Argument(help="Directory containing a generated SynthMeMo-Bench bundle."),
    ],
) -> None:
    """Audit invariants and print partition/split statistics for a benchmark bundle."""
    meta_path = bundle_dir / "metadata.json"
    if not meta_path.exists():
        console.print(f"[bold red]Missing metadata.json in {bundle_dir}[/bold red]")
        raise typer.Exit(code=1)

    metadata = BenchmarkMetadata.model_validate(
        json.loads(meta_path.read_text(encoding="utf-8"))
    )
    report = audit_benchmark_invariants(bundle_dir)

    table = Table(title=f"SynthMeMo-Bench Summary — {metadata.world_name}")
    table.add_column("Split", style="cyan")
    table.add_column("Partition", style="magenta")
    table.add_column("QA Count", justify="right", style="green")

    for split_name, part_counts in metadata.split_partition_qa_counts.items():
        for part_name, count in part_counts.items():
            table.add_row(split_name, part_name, str(count))

    console.print(table)
    console.print(
        f"Docs: t0={report.num_docs_t0}, t1={report.num_docs_t1} | "
        f"2-hop ripple: forget={report.num_ripple_forget}, update={report.num_ripple_update}"
    )

    if not report.passed:
        for err in report.errors:
            console.print(f"[bold red]Invariant violation:[/bold red] {err}")
        raise typer.Exit(code=1)
    console.print("[bold green]Audit status: PASSED (0 violations).[/bold green]")


def _load_retain_test_qas(bundle_dir: Path, limit: int | None) -> list[QAItem]:
    """Load Retain-Test QAs with non-null t0 answers, optionally capped by limit."""
    qas_path = bundle_dir / "qas_test.jsonl"
    if not qas_path.exists():
        console.print(f"[bold red]Missing qas_test.jsonl in {bundle_dir}[/bold red]")
        raise typer.Exit(code=1)
    test_qas = load_qas(qas_path)
    retain_test = [
        q
        for q in test_qas
        if q.partition == Partition.RETAIN and q.answer_t0 is not None
    ]
    selected = retain_test[:limit] if limit is not None else retain_test
    if not selected:
        console.print(
            f"[bold red]No Retain-Test QAs with t0 answers found in {qas_path}[/bold red]"
        )
        raise typer.Exit(code=1)
    return selected


def _report_and_log_contamination(
    result: ContaminationResult,
    settings: RuntimeSettings,
    bundle_dir: Path,
    max_em: float,
    experiment_name: str,
    log_mlflow: bool,
    extra_params: dict[str, str | int | float] | None = None,
) -> None:
    """Print contamination metrics, optionally log to MLflow, and enforce threshold."""
    if log_mlflow:
        run_id = log_contamination_to_mlflow(
            result=result,
            tracking_uri=settings.mlflow_tracking_uri,
            experiment_name=experiment_name,
            bundle_dir=bundle_dir,
            max_allowed_em=max_em,
            extra_params=extra_params,
        )
        console.print(
            f"MLflow run logged: [cyan]{run_id}[/cyan] "
            f"(experiment={experiment_name}, uri={settings.mlflow_tracking_uri})"
        )

    console.print(
        f"Evaluated: {result.evaluated} | EM: {result.exact_matches} "
        f"({result.exact_match_rate:.2%}) | Abstentions: {result.abstentions} | "
        f"Cache hits: {result.cache_hits} | "
        f"Tokens: {result.total_prompt_tokens} in / {result.total_completion_tokens} out"
    )
    if not result.passed_threshold:
        console.print(
            f"[bold red]FAILED contamination threshold[/bold red] "
            f"({result.exact_match_rate:.2%} >= {max_em:.2%})"
        )
        raise typer.Exit(code=1)
    console.print(
        f"[bold green]Contamination check PASSED (<{max_em:.2%} EM).[/bold green]"
    )


@app.command("check-contamination")
def check_contamination_cmd(
    bundle_dir: Annotated[
        Path,
        typer.Argument(help="Directory containing a generated SynthMeMo-Bench bundle."),
    ],
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            "-n",
            min=1,
            help="Optional cap on Retain-Test QAs to probe (default: all Retain-Test QAs).",
        ),
    ] = None,
    max_em: Annotated[
        float,
        typer.Option(
            "--max-em", help="Maximum acceptable EM rate (Gate 0 default: 0.05)."
        ),
    ] = 0.05,
    experiment_name: Annotated[
        str,
        typer.Option("--experiment-name", help="MLflow experiment name."),
    ] = "memo2-eval",
    log_mlflow: Annotated[
        bool,
        typer.Option("--log-mlflow/--no-log-mlflow", help="Log run to MLflow."),
    ] = True,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run the Zero-Memory Executive contamination check via CachedGeminiClient."""
    _configure_logging(verbose)
    settings = RuntimeSettings()
    if not settings.gemini_api_key:
        console.print(
            "[bold red]GEMINI_API_KEY not set.[/bold red] Copy .env.example to .env and add your key."
        )
        raise typer.Exit(code=1)

    retain_test = _load_retain_test_qas(bundle_dir, limit)
    client = CachedGeminiClient(
        cache_db_path=settings.cache_db,
        model=settings.executive_model,
        api_key=settings.gemini_api_key,
    )
    result = run_zero_memory_contamination_check(
        client=client, qas=retain_test, max_allowed_em=max_em
    )
    _report_and_log_contamination(
        result=result,
        settings=settings,
        bundle_dir=bundle_dir,
        max_em=max_em,
        experiment_name=experiment_name,
        log_mlflow=log_mlflow,
    )


@app.command("check-slm-contamination")
def check_slm_contamination_cmd(
    bundle_dir: Annotated[
        Path,
        typer.Argument(help="Directory containing a generated SynthMeMo-Bench bundle."),
    ],
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="HuggingFace Base SLM model ID."),
    ] = "Qwen/Qwen2.5-1.5B-Instruct",
    dtype: Annotated[
        str,
        typer.Option("--dtype", help="Model precision: auto, fp16, bf16, or fp32."),
    ] = "auto",
    device_map: Annotated[
        str,
        typer.Option("--device-map", help="Transformers device_map argument."),
    ] = "auto",
    max_new_tokens: Annotated[
        int,
        typer.Option("--max-new-tokens", min=1, help="Max greedy tokens to decode."),
    ] = 64,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            "-n",
            min=1,
            help="Optional cap on Retain-Test QAs to probe (default: all Retain-Test QAs).",
        ),
    ] = None,
    max_em: Annotated[
        float,
        typer.Option(
            "--max-em", help="Maximum acceptable EM rate (Gate 0 default: 0.05)."
        ),
    ] = 0.05,
    experiment_name: Annotated[
        str,
        typer.Option("--experiment-name", help="MLflow experiment name."),
    ] = "memo2-eval",
    log_mlflow: Annotated[
        bool,
        typer.Option("--log-mlflow/--no-log-mlflow", help="Log run to MLflow."),
    ] = True,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Evaluate an untuned Base SLM on Retain-Test to verify zero contamination."""
    _configure_logging(verbose)
    settings = RuntimeSettings()
    retain_test = _load_retain_test_qas(bundle_dir, limit)
    try:
        generate_fn = make_hf_slm_generator(
            model_name=model,
            dtype=dtype,
            max_new_tokens=max_new_tokens,
            device_map=device_map,
        )
    except (RuntimeError, ValueError) as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc
    result = run_base_slm_contamination_check(
        generate_fn=generate_fn,
        qas=retain_test,
        model_name=model,
        max_allowed_em=max_em,
    )
    _report_and_log_contamination(
        result=result,
        settings=settings,
        bundle_dir=bundle_dir,
        max_em=max_em,
        experiment_name=experiment_name,
        log_mlflow=log_mlflow,
        extra_params={"dtype": dtype, "max_new_tokens": max_new_tokens},
    )


def _parse_sync_backend(backend: str) -> SyncBackend:
    """Validate backend CLI string against supported SyncBackend values."""
    normalized = backend.strip().lower()
    if normalized == "auto":
        return "auto"
    if normalized == "hf":
        return "hf"
    if normalized == "drive":
        return "drive"
    if normalized == "both":
        return "both"
    console.print(
        f"[bold red]Invalid backend {backend!r}.[/bold red] "
        "Expected one of: auto, hf, drive, both."
    )
    raise typer.Exit(code=2)


@app.command("sync-push")
def sync_push_cmd(
    remote_prefix: Annotated[
        str,
        typer.Option("--prefix", "-p", help="Remote path prefix inside store."),
    ] = "artifacts",
    checkpoint_dir: Annotated[
        Path | None,
        typer.Option(
            "--checkpoint-dir",
            help="Optional local checkpoint directory to upload.",
        ),
    ] = None,
    mlflow_uri: Annotated[
        str | None,
        typer.Option(
            "--mlflow-uri",
            help="Override MLflow tracking URI (defaults to MLFLOW_TRACKING_URI).",
        ),
    ] = None,
    include_mlruns: Annotated[
        bool,
        typer.Option(
            "--include-mlruns/--no-mlruns",
            help="Also upload sibling mlruns directory when present.",
        ),
    ] = True,
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            "-b",
            help="Sync backend: auto, hf, drive, or both.",
        ),
    ] = "auto",
    drive_dir: Annotated[
        Path | None,
        typer.Option(
            "--drive-dir",
            help="Override MEMO2_DRIVE_DIR for Google Drive / local directory sync.",
        ),
    ] = None,
    hf_repo: Annotated[
        str | None,
        typer.Option("--hf-repo", help="Override MEMO2_HF_REPO (owner/repo)."),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Upload checkpoints and MLflow SQLite snapshots to HF Hub / Google Drive."""
    _configure_logging(verbose)
    settings = RuntimeSettings()
    sync_backend = _parse_sync_backend(backend)
    try:
        stores = resolve_stores(
            backend=sync_backend,
            hf_token=settings.hf_token,
            hf_repo=hf_repo or settings.memo2_hf_repo,
            drive_dir=drive_dir or settings.memo2_drive_dir,
        )
        results = push_artifacts(
            stores=stores,
            remote_prefix=remote_prefix,
            checkpoint_dir=checkpoint_dir,
            mlflow_tracking_uri=mlflow_uri or settings.mlflow_tracking_uri,
            include_mlruns=include_mlruns,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        console.print(f"[bold red]Sync push failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    for res in results:
        console.print(
            f"[green]Pushed[/green] backend=[cyan]{res.backend}[/cyan] "
            f"prefix=[cyan]{res.remote_prefix}[/cyan] "
            f"ckpt_files={len(res.checkpoint_files)} "
            f"mlflow_db={res.mlflow_db_synced} "
            f"mlruns_files={len(res.mlruns_files)}"
        )


@app.command("sync-pull")
def sync_pull_cmd(
    remote_prefix: Annotated[
        str,
        typer.Option("--prefix", "-p", help="Remote path prefix inside store."),
    ] = "artifacts",
    checkpoint_dir: Annotated[
        Path | None,
        typer.Option(
            "--checkpoint-dir",
            help="Destination directory for restored checkpoint files.",
        ),
    ] = None,
    mlflow_uri: Annotated[
        str | None,
        typer.Option(
            "--mlflow-uri",
            help="Destination SQLite tracking URI (defaults to MLFLOW_TRACKING_URI).",
        ),
    ] = None,
    mlflow_db_name: Annotated[
        str,
        typer.Option(
            "--mlflow-db-name",
            help="Remote SQLite filename under {prefix}/mlflow/.",
        ),
    ] = "mlflow.db",
    mlruns_dir: Annotated[
        Path | None,
        typer.Option(
            "--mlruns-dir",
            help="Optional local destination directory for mlruns.",
        ),
    ] = None,
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            "-b",
            help="Source backend: auto, hf, or drive.",
        ),
    ] = "auto",
    drive_dir: Annotated[
        Path | None,
        typer.Option(
            "--drive-dir",
            help="Override MEMO2_DRIVE_DIR for Google Drive / local directory sync.",
        ),
    ] = None,
    hf_repo: Annotated[
        str | None,
        typer.Option("--hf-repo", help="Override MEMO2_HF_REPO (owner/repo)."),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Download checkpoints and MLflow SQLite snapshots from HF Hub / Google Drive."""
    _configure_logging(verbose)
    settings = RuntimeSettings()
    sync_backend = _parse_sync_backend(backend)
    if sync_backend == "both":
        console.print(
            "[bold red]Use a single source backend for sync-pull (auto, hf, or drive).[/bold red]"
        )
        raise typer.Exit(code=2)
    try:
        stores = resolve_stores(
            backend=sync_backend,
            hf_token=settings.hf_token,
            hf_repo=hf_repo or settings.memo2_hf_repo,
            drive_dir=drive_dir or settings.memo2_drive_dir,
        )
        res = pull_artifacts(
            store=stores[0],
            remote_prefix=remote_prefix,
            checkpoint_dir=checkpoint_dir,
            mlflow_tracking_uri=mlflow_uri or settings.mlflow_tracking_uri,
            mlflow_db_filename=mlflow_db_name,
            mlruns_dir=mlruns_dir,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        console.print(f"[bold red]Sync pull failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Pulled[/green] backend=[cyan]{res.backend}[/cyan] "
        f"prefix=[cyan]{res.remote_prefix}[/cyan] "
        f"ckpt_files={len(res.checkpoint_files)} "
        f"mlflow_db={res.mlflow_db_synced} "
        f"mlruns_files={len(res.mlruns_files)}"
    )


@app.command("sync-smoke-test")
def sync_smoke_test_cmd(
    remote_prefix: Annotated[
        str | None,
        typer.Option("--prefix", "-p", help="Optional remote prefix for smoke test."),
    ] = None,
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            "-b",
            help="Target backend(s): auto, hf, drive, or both.",
        ),
    ] = "auto",
    drive_dir: Annotated[
        Path | None,
        typer.Option(
            "--drive-dir",
            help="Override MEMO2_DRIVE_DIR for Google Drive / local directory sync.",
        ),
    ] = None,
    hf_repo: Annotated[
        str | None,
        typer.Option("--hf-repo", help="Override MEMO2_HF_REPO (owner/repo)."),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Verify round-trip upload/download of a dummy checkpoint and MLflow SQLite run."""
    _configure_logging(verbose)
    settings = RuntimeSettings()
    sync_backend = _parse_sync_backend(backend)
    try:
        stores = resolve_stores(
            backend=sync_backend,
            hf_token=settings.hf_token,
            hf_repo=hf_repo or settings.memo2_hf_repo,
            drive_dir=drive_dir or settings.memo2_drive_dir,
        )
        report = run_sync_smoke_test(stores=stores, remote_prefix=remote_prefix)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        console.print(f"[bold red]Sync smoke test failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    for res in report.results:
        console.print(
            f"Backend=[cyan]{res.backend}[/cyan] | prefix=[cyan]{res.remote_prefix}[/cyan] | "
            f"ckpt_ok={res.checkpoint_verified} | mlflow_ok={res.mlflow_run_verified} | "
            f"files={res.verified_files} | run_id={res.run_id}"
        )
    if not report.passed:
        console.print("[bold red]Sync smoke test FAILED.[/bold red]")
        raise typer.Exit(code=1)
    console.print("[bold green]Sync smoke test PASSED.[/bold green]")


if __name__ == "__main__":
    app()
