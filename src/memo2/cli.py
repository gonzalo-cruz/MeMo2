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
    audit_benchmark_invariants,
    run_zero_memory_contamination_check,
)
from memo2.executive.client import CachedGeminiClient
from memo2.schemas import BenchmarkMetadata, Partition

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


@app.command("check-contamination")
def check_contamination_cmd(
    bundle_dir: Annotated[
        Path,
        typer.Argument(help="Directory containing a generated SynthMeMo-Bench bundle."),
    ],
    limit: Annotated[
        int,
        typer.Option(
            "--limit", "-n", min=1, help="Number of Retain-Test QAs to probe."
        ),
    ] = 30,
    max_em: Annotated[
        float,
        typer.Option(
            "--max-em", help="Maximum acceptable EM rate (Gate 0 default: 0.05)."
        ),
    ] = 0.05,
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

    test_qas = load_qas(bundle_dir / "qas_test.jsonl")
    retain_direct = [
        q
        for q in test_qas
        if q.partition == Partition.RETAIN and q.answer_t0 is not None
    ][:limit]

    client = CachedGeminiClient(
        cache_db_path=settings.cache_db,
        model=settings.executive_model,
        api_key=settings.gemini_api_key,
    )
    result = run_zero_memory_contamination_check(
        client=client, qas=retain_direct, max_allowed_em=max_em
    )
    console.print(
        f"Evaluated: {result.evaluated} | EM: {result.exact_matches} "
        f"({result.exact_match_rate:.2%}) | Abstentions: {result.abstentions} | "
        f"Cache hits: {result.cache_hits} | "
        f"Tokens: {result.total_prompt_tokens} in / {result.total_completion_tokens} out"
    )
    if not result.passed_threshold:
        console.print(
            f"[bold red]FAILED contamination threshold[/bold red] ({result.exact_match_rate:.2%} >= {max_em:.2%})"
        )
        raise typer.Exit(code=1)
    console.print("[bold green]Contamination check PASSED (<5% EM).[/bold green]")


if __name__ == "__main__":
    app()
