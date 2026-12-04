"""CLI entrypoint for comparative RAG benchmarking."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

from vrag.chunker import extract_pdf_pages
from vrag.corpus import run_curated_corpus_benchmark
from vrag.evaluator import (
    ComparativeEvaluator,
    PairedStatisticalResult,
    TrialGroup,
    _build_pdf_claim_oracle,
    _build_simulation_evaluator,
    baseline_verified_pairs,
    compute_suite_statistics,
    export_summary_json,
    export_telemetry_csv,
    run_pdf_benchmark,
)
from vrag.generator import OllamaHealthReport, diagnose_ollama
from vrag.models import APPROVED_MODELS, STANDARDIZED_SUMMARIZATION_PROMPT, TrialTelemetry
from vrag.ui import launch_ui

console = Console()

# --- Formatting & Rich Table Renderers ---


def format_metric_value(value: float, unit: str, signed: bool = False) -> str:
    """Format a metric value with its unit ('%' or 's')."""
    sign = "+" if signed else ""
    return f"{value:{sign}.4f}s" if unit == "s" else f"{value:{sign}.2f}%"


def render_comparison_table(results: list[PairedStatisticalResult]) -> Table:
    """Build a Rich comparative table for Condition A vs Condition B across the 4 core metrics."""
    table = Table(title="Condition A (Base RAG) vs. Condition B (Verification-Driven RAG)")
    for label, style, justify in (
        ("Metric", "bold cyan", "left"),
        ("Base (Mean)", None, "right"),
        ("Verified (Mean)", None, "right"),
        ("Delta", "bold green", "right"),
        ("SD", None, "right"),
        ("Err Red", None, "right"),
        ("t-stat", None, "right"),
        ("p-value", "bold yellow", "right"),
    ):
        table.add_column(label, style=style, justify=justify, no_wrap=(label == "Metric"))  # type: ignore[arg-type]

    for res in results:
        table.add_row(
            res.metric_name,
            format_metric_value(res.mean_baseline_a, res.unit),
            format_metric_value(res.mean_verified_b, res.unit),
            format_metric_value(res.mean_delta, res.unit, signed=True),
            f"{res.std_delta:.2f}",
            f"{res.pct_error_reduction:+.1f}%",
            f"{res.t_statistic:.4f}",
            f"{res.t_pvalue:.4e}",
        )
    return table


def render_trial_telemetry_table(trials: list[TrialTelemetry]) -> Table:
    """Build a per-trial Rich table showing the 4 core metrics, confusion matrix, and RAM usage."""
    table = Table(title="Per-Trial Execution Telemetry")
    for label, style, justify in (
        ("Trial ID", "cyan", "left"),
        ("Model", "magenta", "left"),
        ("Mode", None, "left"),
        ("FActScore (%)", None, "right"),
        ("NLI Consistency (%)", None, "right"),
        ("Citation Acc (%)", None, "right"),
        ("Latency (s)", None, "right"),
        ("TP/TN/FP/FN", None, "center"),
        ("RAM (MB)", None, "right"),
    ):
        table.add_column(label, style=style, justify=justify)  # type: ignore[arg-type]

    for t in trials:
        cm = t.confusion_matrix
        table.add_row(
            t.trial_id,
            t.model_name,
            t.mode.value,
            f"{t.factual_precision_pct:.1f}%",
            f"{t.entailment_consistency_pct:.1f}%",
            f"{t.citation_accuracy_pct:.1f}%",
            f"{t.computational_latency_sec:.4f}s",
            f"{cm.tp}/{cm.tn}/{cm.fp}/{cm.fn}",
            f"{t.peak_ram_mb:.1f}",
        )
    return table


def render_model_comparison_table(
    pairs: list[tuple[TrialTelemetry, TrialTelemetry]],
) -> Table:
    """Build a per-model Rich table showing visible hallucination reduction (Base -> Verified)."""
    table = Table(title="Hallucination Reduction by Model (8B Tier)")
    for label, style, justify in (
        ("Model", "bold magenta", "left"),
        ("Base Halluc (%)", None, "right"),
        ("Verified Halluc (%)", "bold green", "right"),
        ("Intrinsic (A->B)", None, "center"),
        ("Extrinsic (A->B)", None, "center"),
        ("Verified FActScore", None, "right"),
    ):
        table.add_column(label, style=style, justify=justify)  # type: ignore[arg-type]

    grouped: dict[str, list[tuple[TrialTelemetry, TrialTelemetry]]] = {}
    for pair in pairs:
        grouped.setdefault(pair[0].model_name, []).append(pair)

    for model_name, model_pairs in grouped.items():
        n = len(model_pairs)
        base_h = sum(a.hallucination_error_rate_pct for a, _ in model_pairs) / n
        ver_h = sum(b.hallucination_error_rate_pct for _, b in model_pairs) / n
        intr_a = sum(a.intrinsic_hallucinations for a, _ in model_pairs)
        intr_b = sum(b.intrinsic_hallucinations for _, b in model_pairs)
        extr_a = sum(a.extrinsic_hallucinations for a, _ in model_pairs)
        extr_b = sum(b.extrinsic_hallucinations for _, b in model_pairs)
        ver_fs = sum(b.factual_precision_pct for _, b in model_pairs) / n
        table.add_row(
            model_name,
            f"{base_h:.1f}%",
            f"{ver_h:.1f}%",
            f"{intr_a} -> {intr_b}",
            f"{extr_a} -> {extr_b}",
            f"{ver_fs:.1f}%",
        )
    return table


def _export_and_print_results(
    groups: list[TrialGroup],
    stats: list[PairedStatisticalResult],
    output_dir: Path | str,
) -> None:
    """Persist CSV/JSON artifacts (A, B1, B2) and render Rich comparative summary tables."""
    all_trials = [t for group in groups for t in group]
    out_path = Path(output_dir)
    export_telemetry_csv(all_trials, out_path / "telemetry.csv")
    export_summary_json(all_trials, stats, out_path / "summary.json")
    console.print(render_trial_telemetry_table(all_trials))
    console.print(render_model_comparison_table(baseline_verified_pairs(groups)))
    console.print(render_comparison_table(stats))


# --- Benchmark & Diagnostics Runners ---

_DEMO_PDF_BYTES = (
    b"Bang et al. (2025) evaluated lightweight 8B open-source models including "
    b"Llama-3.1-8B-Instruct on HalluLens, finding 48.37% baseline error rates. "
    b"Chaduvula et al. (2026) evaluated Qwen3-8B at a 42.4% unaligned baseline. "
    b"Kadavath et al. (2022) showed smaller models act overconfident when wrong.\f"
    b"Wang et al. (2025) proposed dynamic semantic chunking using cosine similarity thresholds. "
    b"Qian et al. (2025) introduced VeriCite to prune unentailed claims via sentence-level NLI."
)


def run_pdf_directory_benchmark(
    pdf_dir: Path | str,
    query: str = STANDARDIZED_SUMMARIZATION_PROMPT,
    models: tuple[str, ...] = APPROVED_MODELS,
    top_k: int = 5,
    simulation_mode: bool = False,
) -> tuple[list[TrialGroup], list[PairedStatisticalResult]]:
    """Run the comparative benchmark across every PDF file in a directory."""
    dir_path = Path(pdf_dir)
    pdf_paths = sorted(dir_path.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in directory: {dir_path}")

    documents = []
    for pdf_path in pdf_paths:
        pdf_bytes = pdf_path.read_bytes()
        # The lexical oracle only grades the scripted simulator; live runs use the grader.
        oracle = _build_pdf_claim_oracle(extract_pdf_pages(pdf_bytes)) if simulation_mode else None
        documents.append((pdf_path.stem or "academic_paper", pdf_bytes, query, oracle))

    evaluator = _build_simulation_evaluator() if simulation_mode else ComparativeEvaluator()
    with evaluator:
        groups = evaluator.run_sequential_model_sweep(
            documents=documents,
            models=models,
            top_k=top_k,
        )
    return groups, compute_suite_statistics(baseline_verified_pairs(groups))


def run_synthetic_demo_benchmark(output_dir: Path | str) -> list[PairedStatisticalResult]:
    """Run an offline deterministic 2-model benchmark sweep and export CSV/JSON artifacts."""
    groups, stats = run_pdf_benchmark(
        pdf_bytes=_DEMO_PDF_BYTES,
        pdf_name="thesis_demo.pdf",
        models=APPROVED_MODELS,
        top_k=5,
        simulation_mode=True,
    )
    _export_and_print_results(groups, stats, output_dir)
    return stats


def run_doctor_check(report_override: OllamaHealthReport | None = None) -> int:
    """Run health check against local Ollama service and print rich diagnostics."""
    report = report_override if report_override is not None else diagnose_ollama()
    status_style = "bold green" if report.is_online else "bold red"
    status_label = "ONLINE" if report.is_online else "OFFLINE"

    console.print("\n[bold]vrag Environment Doctor[/bold]")
    console.print(
        f"Ollama Daemon: [{status_style}]{status_label}[/{status_style}] ({report.base_url})"
    )
    console.print(f"Status Note:   {report.message}\n")

    if report.is_online:
        console.print(f"[bold cyan]Installed Models ({len(report.installed_models)}):[/bold cyan]")
        for m in report.installed_models:
            console.print(f"  • {m}")
        if report.missing_approved_models:
            console.print(
                f"\n[bold yellow]Missing Approved Models "
                f"({len(report.missing_approved_models)}):[/bold yellow]"
            )
            for m in report.missing_approved_models:
                console.print(f"  • {m} (Run: ollama pull {m})")
        else:
            console.print(
                "\n[bold green]✓ All approved thesis models are present and ready.[/bold green]"
            )
    else:
        console.print("[bold yellow]Troubleshooting & Remediation Steps:[/bold yellow]")
        for idx, step in enumerate(report.troubleshooting_steps, 1):
            console.print(f"  {idx}. {step}")

    return 0 if (report.is_online and not report.missing_approved_models) else 1


EXIT_OLLAMA_UNAVAILABLE = 2
DEFAULT_OUTPUT_DIR = Path("outputs")


def _resolve_output_dir(requested: str | None, simulated: bool) -> Path:
    """Honour --output-dir; by default keep simulated results out of live results' folder."""
    if requested:
        return Path(requested)
    return DEFAULT_OUTPUT_DIR / "simulation" if simulated else DEFAULT_OUTPUT_DIR


def _resolve_simulation_mode(force_simulation: bool, target_label: str) -> bool | None:
    """Return True to simulate, False to run live, or None if live Ollama is not ready.

    Live benchmarks never fall back to the scripted simulator on their own: simulated
    results require an explicit --simulation flag.
    """
    if force_simulation:
        return True
    health = diagnose_ollama()
    if health.is_online and not health.missing_approved_models:
        return False
    console.print(f"[bold red]Cannot run the {target_label} benchmark live.[/bold red]")
    run_doctor_check(report_override=health)
    console.print(
        "\nFix the issue above, or re-run with --simulation to use the scripted offline "
        "simulator (its rows are labelled simulated=true and are not thesis evidence)."
    )
    return None


# --- CLI Entrypoint ---


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for vrag."""
    parser = argparse.ArgumentParser(
        prog="vrag",
        description="Comparative Benchmarking Harness: Baseline vs. Verification-Driven RAG",
    )
    parser.add_argument("--pdf", type=str, help="Path to academic PDF file to benchmark.")
    parser.add_argument(
        "--pdf-dir",
        type=str,
        help="Path to directory of academic PDF files to benchmark (e.g. pdfs).",
    )
    parser.add_argument(
        "--corpus",
        type=str,
        help="Path to curated benchmark corpus directory (e.g. data/benchmark_corpus).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=STANDARDIZED_SUMMARIZATION_PROMPT,
        help="Prompt query to run across Condition A and Condition B.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Directory to write telemetry.csv and summary.json "
            "(default: outputs, or outputs/simulation for simulated runs)."
        ),
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run deterministic offline comparative benchmark across the 2 approved 8B models.",
    )
    parser.add_argument(
        "--simulation",
        action="store_true",
        help="Force deterministic offline simulation mode.",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Diagnose local Ollama daemon connectivity and approved models.",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch the 100% local web UI on http://127.0.0.1:<port>.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for the local web UI server (default: 8000).",
    )
    args = parser.parse_args(argv)

    if args.doctor:
        return run_doctor_check()

    if args.ui:
        return launch_ui(
            host="127.0.0.1", port=args.port, output_dir=args.output_dir or DEFAULT_OUTPUT_DIR
        )

    if args.corpus:
        sim_mode = _resolve_simulation_mode(args.simulation, "curated corpus")
        if sim_mode is None:
            return EXIT_OLLAMA_UNAVAILABLE
        groups, stats = run_curated_corpus_benchmark(
            corpus_dir=Path(args.corpus),
            models=APPROVED_MODELS,
            top_k=5,
            simulation_mode=sim_mode,
        )
        _export_and_print_results(groups, stats, _resolve_output_dir(args.output_dir, sim_mode))
        return 0

    if args.pdf_dir:
        sim_mode = _resolve_simulation_mode(args.simulation, "PDF directory")
        if sim_mode is None:
            return EXIT_OLLAMA_UNAVAILABLE
        groups, stats = run_pdf_directory_benchmark(
            pdf_dir=Path(args.pdf_dir),
            query=args.query,
            models=APPROVED_MODELS,
            top_k=5,
            simulation_mode=sim_mode,
        )
        _export_and_print_results(groups, stats, _resolve_output_dir(args.output_dir, sim_mode))
        return 0

    if args.demo or not args.pdf:
        run_synthetic_demo_benchmark(output_dir=_resolve_output_dir(args.output_dir, True))
        return 0

    pdf_path = Path(args.pdf)
    sim_mode = _resolve_simulation_mode(args.simulation, "PDF")
    if sim_mode is None:
        return EXIT_OLLAMA_UNAVAILABLE
    groups, stats = run_pdf_benchmark(
        pdf_bytes=pdf_path.read_bytes(),
        pdf_name=pdf_path.name,
        query=args.query,
        models=APPROVED_MODELS,
        top_k=5,
        simulation_mode=sim_mode,
    )
    _export_and_print_results(groups, stats, _resolve_output_dir(args.output_dir, sim_mode))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
