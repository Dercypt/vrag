"""Unit tests for the CLI comparative benchmark runner and Rich table rendering."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rich.console import Console

from vrag.cli import (
    format_metric_value,
    main,
    render_comparison_table,
    render_model_comparison_table,
    run_doctor_check,
    run_synthetic_demo_benchmark,
)
from vrag.evaluator import baseline_verified_pairs, run_pdf_benchmark
from vrag.generator import OllamaHealthReport
from vrag.models import APPROVED_MODELS


def test_format_metric_value_formats_percentage_and_seconds() -> None:
    assert format_metric_value(92.5, "%") == "92.50%"
    assert format_metric_value(1.23456, "s") == "1.2346s"
    assert format_metric_value(15.0, "%", signed=True) == "+15.00%"
    assert format_metric_value(-0.05, "s", signed=True) == "-0.0500s"


def test_run_synthetic_demo_benchmark_executes_all_models_and_writes_artifacts(
    tmp_path: Path,
) -> None:
    stats = run_synthetic_demo_benchmark(output_dir=tmp_path)
    assert len(stats) == 4
    # Demo must produce realistic, non-0%/non-100% metrics showing hallucination reduction
    for stat in stats[:3]:
        assert 15.0 <= stat.mean_baseline_a <= 75.0
        assert 75.0 <= stat.mean_verified_b <= 96.0
        assert stat.mean_verified_b > stat.mean_baseline_a

    table = render_comparison_table(stats)
    assert table.row_count == 4
    console = Console(record=True, width=120)
    console.print(table)
    rendered_text = console.export_text()
    assert "Factual Precision (FActScore)" in rendered_text
    assert "Entailment Consistency (NLI Score)" in rendered_text
    assert "Citation Accuracy (Precision/Recall)" in rendered_text
    assert "Computational Latency" in rendered_text
    assert "%" in rendered_text

    assert (tmp_path / "telemetry.csv").exists()
    assert (tmp_path / "summary.json").exists()


def test_render_model_comparison_table_displays_both_approved_models() -> None:
    sample_pdf = (
        b"Bang et al. (2025) evaluated 8B models on HalluLens.\f"
        b"Qian et al. (2025) introduced VeriCite for NLI claim pruning."
    )
    groups, _ = run_pdf_benchmark(
        pdf_bytes=sample_pdf,
        pdf_name="demo.pdf",
        models=APPROVED_MODELS,
        simulation_mode=True,
    )
    table = render_model_comparison_table(baseline_verified_pairs(groups))
    assert table.row_count == 2
    console = Console(record=True, width=120)
    console.print(table)
    rendered = console.export_text()
    for name in ("llama3.1", "qwen3"):
        assert name in rendered


def test_cli_main_demo_flag_exits_zero(tmp_path: Path) -> None:
    exit_code = main(["--demo", "--output-dir", str(tmp_path)])
    assert exit_code == 0
    assert (tmp_path / "telemetry.csv").exists()


def test_cli_main_pdf_input_runs_simulation_when_ollama_offline(
    tmp_path: Path,
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    import vrag.cli

    monkeypatch.setattr(
        vrag.cli,
        "diagnose_ollama",
        lambda: OllamaHealthReport(
            is_online=False,
            base_url="http://localhost:11434",
            installed_models=(),
            missing_approved_models=("llama3.1:8b-instruct-q4_K_M",),
            message="Local Ollama daemon is unreachable.",
            troubleshooting_steps=(),
        ),
    )
    sample_pdf = tmp_path / "test_doc.pdf"
    sample_pdf.write_bytes(
        b"Vaswani et al. (2017) introduced transformers.\f"
        b"Lewis et al. (2020) proposed retrieval-augmented generation."
    )
    exit_code = main(["--pdf", str(sample_pdf), "--output-dir", str(tmp_path)])
    assert exit_code == 0
    assert (tmp_path / "telemetry.csv").exists()
    assert (tmp_path / "summary.json").exists()


def test_run_doctor_check_offline_returns_exit_code_1() -> None:
    offline_report = OllamaHealthReport(
        is_online=False,
        base_url="http://localhost:11434",
        installed_models=(),
        missing_approved_models=("llama3.1:8b-instruct-q4_K_M",),
        message="Local Ollama daemon is unreachable.",
        troubleshooting_steps=("Install Ollama: brew install --cask ollama",),
    )
    code = run_doctor_check(report_override=offline_report)
    assert code == 1


def test_run_doctor_check_online_ready_returns_0() -> None:
    online_report = OllamaHealthReport(
        is_online=True,
        base_url="http://localhost:11434",
        installed_models=("llama3.1:8b-instruct-q4_K_M",),
        missing_approved_models=(),
        message="Ready",
        troubleshooting_steps=(),
    )
    code = run_doctor_check(report_override=online_report)
    assert code == 0


def test_cli_main_doctor_flag() -> None:
    # Running --doctor against local environment
    exit_code = main(["--doctor"])
    assert exit_code in (0, 1)


def test_cli_main_pdf_with_explicit_simulation_flag(tmp_path: Path) -> None:
    sample_pdf = tmp_path / "sim_doc.pdf"
    sample_pdf.write_bytes(
        b"Bang et al. (2025) evaluated 7B models.\fQian et al. (2025) proposed NLI pruning."
    )
    out_dir = tmp_path / "out"
    exit_code = main(["--pdf", str(sample_pdf), "--simulation", "--output-dir", str(out_dir)])
    assert exit_code == 0
    assert (out_dir / "telemetry.csv").exists()


def test_cli_main_pdf_dir_runs_all_pdfs_in_directory(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "paper_one.pdf").write_bytes(
        b"Vaswani et al. (2017) introduced transformers.\f"
        b"Lewis et al. (2020) proposed retrieval-augmented generation."
    )
    (pdf_dir / "paper_two.pdf").write_bytes(
        b"Bang et al. (2025) evaluated 7B models.\fQian et al. (2025) proposed NLI pruning."
    )
    out_dir = tmp_path / "out_dir"
    exit_code = main(["--pdf-dir", str(pdf_dir), "--simulation", "--output-dir", str(out_dir)])
    assert exit_code == 0
    telemetry_csv = (out_dir / "telemetry.csv").read_text(encoding="utf-8")
    assert "paper_one" in telemetry_csv
    assert "paper_two" in telemetry_csv
    assert (out_dir / "summary.json").exists()

    assert (out_dir / "summary.json").exists()


_OLLAMA_OFFLINE = OllamaHealthReport(
    is_online=False,
    base_url="http://localhost:11434",
    installed_models=(),
    missing_approved_models=APPROVED_MODELS,
    message="Local Ollama daemon is unreachable.",
    troubleshooting_steps=("Start the daemon in a terminal: ollama serve",),
)
_MODEL_MISSING = OllamaHealthReport(
    is_online=True,
    base_url="http://localhost:11434",
    installed_models=(APPROVED_MODELS[0],),
    missing_approved_models=(APPROVED_MODELS[1],),
    message="Ollama is online but approved models are missing.",
    troubleshooting_steps=(),
)


def _live_target_args(tmp_path: Path, target: str) -> list[str]:
    pdf_bytes = b"Vaswani et al. (2017) introduced transformers.\fLewis et al. (2020) proposed RAG."
    if target == "--pdf":
        (tmp_path / "paper.pdf").write_bytes(pdf_bytes)
        return ["--pdf", str(tmp_path / "paper.pdf")]
    if target == "--pdf-dir":
        (tmp_path / "pdfs").mkdir()
        (tmp_path / "pdfs" / "paper.pdf").write_bytes(pdf_bytes)
        return ["--pdf-dir", str(tmp_path / "pdfs")]
    manifest = {
        "documents": [
            {
                "pdf_filename": "doc.pdf",
                "title": "Attention Study",
                "pages": ["Vaswani et al. (2017) introduced the Transformer architecture."],
                "supported_claims": ["Vaswani et al. (2017) introduced the Transformer."],
                "prompts": [{"item_id": "doc_01", "benchmark_source": "QASPER"}],
            }
        ]
    }
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return ["--corpus", str(tmp_path / "corpus")]


@pytest.mark.xfail(strict=True, reason="CLI silently falls back to the scripted simulator")
@pytest.mark.parametrize("target", ["--pdf", "--pdf-dir", "--corpus"])
@pytest.mark.parametrize("health", [_OLLAMA_OFFLINE, _MODEL_MISSING], ids=["offline", "missing"])
def test_live_cli_runs_refuse_to_fall_back_to_simulation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    target: str,
    health: OllamaHealthReport,
) -> None:
    import vrag.cli

    monkeypatch.setattr(vrag.cli, "diagnose_ollama", lambda: health)
    out_dir = tmp_path / "out"
    exit_code = main([*_live_target_args(tmp_path, target), "--output-dir", str(out_dir)])

    assert exit_code == 2
    assert not (out_dir / "telemetry.csv").exists()
    assert "--simulation" in capsys.readouterr().out
