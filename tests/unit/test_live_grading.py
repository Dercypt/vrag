"""Live benchmark entry points must leave grading to the independent DeBERTa grader (Table 4).

The lexical claim oracle only exists for the offline simulator; live runs must pass
`ground_truth_fn=None` so `ComparativeEvaluator`'s DeBERTa-v3-large grader decides support.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import vrag.cli
import vrag.corpus
import vrag.evaluator
import vrag.ui
from vrag.generator import OllamaHealthReport

SAMPLE_PDF = (
    b"Vaswani et al. (2017) introduced the Transformer architecture.\f"
    b"Lewis et al. (2020) proposed retrieval-augmented generation."
)
LIVE_USES_LEXICAL_ORACLE = pytest.mark.xfail(
    strict=True, reason="live entry points still pass the lexical word-overlap oracle"
)
MODES = [
    pytest.param(False, marks=LIVE_USES_LEXICAL_ORACLE, id="live"),
    pytest.param(True, id="sim"),
]


class _SweepCaptured(Exception):
    """Raised by the stub evaluator once it has recorded the sweep documents."""


class _CapturingEvaluator:
    def __init__(self, captured: list[tuple[Any, ...]]) -> None:
        self._captured = captured

    def __enter__(self) -> _CapturingEvaluator:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def run_sequential_model_sweep(self, documents: list[tuple[Any, ...]], **_: Any) -> list[Any]:
        self._captured.extend(documents)
        raise _SweepCaptured


def _capture_sweeps(monkeypatch: pytest.MonkeyPatch, module: ModuleType) -> list[tuple[Any, ...]]:
    captured: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        module, "ComparativeEvaluator", lambda *a, **k: _CapturingEvaluator(captured)
    )
    monkeypatch.setattr(
        module, "_build_simulation_evaluator", lambda: _CapturingEvaluator(captured)
    )
    return captured


def _assert_oracles(documents: list[tuple[Any, ...]], simulation_mode: bool) -> None:
    assert documents, "sweep received no documents"
    for doc in documents:
        assert (doc[3] is not None) is simulation_mode, f"{doc[0]}: oracle={doc[3]!r}"


@pytest.mark.parametrize("simulation_mode", MODES)
def test_run_pdf_benchmark_uses_oracle_only_in_simulation(
    monkeypatch: pytest.MonkeyPatch, simulation_mode: bool
) -> None:
    captured = _capture_sweeps(monkeypatch, vrag.evaluator)
    with pytest.raises(_SweepCaptured):
        vrag.evaluator.run_pdf_benchmark(pdf_bytes=SAMPLE_PDF, simulation_mode=simulation_mode)
    _assert_oracles(captured, simulation_mode)


@pytest.mark.parametrize("simulation_mode", MODES)
def test_pdf_directory_benchmark_uses_oracle_only_in_simulation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, simulation_mode: bool
) -> None:
    (tmp_path / "paper.pdf").write_bytes(SAMPLE_PDF)
    captured = _capture_sweeps(monkeypatch, vrag.cli)
    with pytest.raises(_SweepCaptured):
        vrag.cli.run_pdf_directory_benchmark(pdf_dir=tmp_path, simulation_mode=simulation_mode)
    _assert_oracles(captured, simulation_mode)


@pytest.mark.parametrize("simulation_mode", MODES)
def test_curated_corpus_benchmark_uses_oracle_only_in_simulation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, simulation_mode: bool
) -> None:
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
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    captured = _capture_sweeps(monkeypatch, vrag.corpus)
    with pytest.raises(_SweepCaptured):
        vrag.corpus.run_curated_corpus_benchmark(
            corpus_dir=tmp_path, simulation_mode=simulation_mode
        )
    _assert_oracles(captured, simulation_mode)


@pytest.mark.parametrize("simulation_mode", MODES)
def test_ui_benchmark_inputs_use_oracle_only_in_simulation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, simulation_mode: bool
) -> None:
    monkeypatch.setattr(
        vrag.ui,
        "diagnose_ollama",
        lambda: OllamaHealthReport(
            is_online=True,
            base_url="http://localhost:11434",
            installed_models=(),
            missing_approved_models=(),
            message="Ready",
            troubleshooting_steps=(),
        ),
    )
    body = {
        "source_filter": "Manual",
        "manual_pdfs": [
            {"pdf_name": "paper.pdf", "pdf_base64": base64.b64encode(SAMPLE_PDF).decode("ascii")}
        ],
        "mode": "simulation" if simulation_mode else "live",
    }
    state = vrag.ui._BenchmarkUIState(output_dir=tmp_path)
    sweep_docs, _, sim_mode = vrag.ui._prepare_benchmark_inputs(body, state)
    assert sim_mode is simulation_mode
    _assert_oracles(sweep_docs, simulation_mode)
