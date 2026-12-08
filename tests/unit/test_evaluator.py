"""Unit tests for ComparativeEvaluator end-to-end execution, RAM telemetry, and CSV/JSON export."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from vrag.evaluator import (
    ComparativeEvaluator,
    compute_suite_statistics,
    export_summary_json,
    export_telemetry_csv,
    get_peak_ram_mb,
)
from vrag.generator import OllamaGenerator
from vrag.models import NLILabel, NLIScore, PipelineMode


def test_get_peak_ram_mb_returns_positive_value() -> None:
    ram = get_peak_ram_mb()
    assert ram > 0.0


def test_get_peak_ram_mb_returns_zero_without_psutil_or_resource(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Edge case: neither psutil nor POSIX `resource` available -> report 0.0, never crash."""
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setitem(sys.modules, "resource", None)
    assert get_peak_ram_mb() == 0.0


def test_package_imports_without_posix_resource_module() -> None:
    """Windows 11 lab target: vrag must import where the `resource` module does not exist."""
    src_dir = Path(__file__).resolve().parents[2] / "src"
    proc = subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['resource'] = None; import vrag.cli"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(src_dir)},
    )
    assert proc.returncode == 0, proc.stderr


def test_comparative_evaluator_runs_paired_trial_and_exports_csv_json(tmp_path: Path) -> None:
    pdf_bytes = (
        b"Vaswani et al. (2017) introduced the Transformer architecture using self-attention. "
        b"Self-attention computes pairwise token interactions in parallel.\f"
        b"Lewis et al. (2020) proposed Retrieval-Augmented Generation for knowledge-intensive NLP."
    )

    def fake_embed(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.5] if "Transformer" in t else [0.5, 1.0] for t in texts]

    def fake_http_post(_url: str, payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("keep_alive") == 0:
            return {"done": True}
        prompt_text = str(payload.get("prompt", ""))
        if "Semantic Context:" in prompt_text:
            # Condition B draft: 1 valid entailed sentence + 1 fabricated citation sentence
            return {
                "response": (
                    "Vaswani et al. (2017) introduced the Transformer architecture [C1]. "
                    "According to (FakeAuthor, 2025), RNNs are faster than attention [C1]."
                )
            }
        # Condition A unverified draft: 1 valid sentence + 1 unentailed hallucination
        return {
            "response": (
                "Vaswani et al. (2017) introduced the Transformer architecture. "
                "Transformers completely eliminate all weights and parameters."
            )
        }

    def fake_nli(_premise: str, hypothesis: str) -> NLIScore:
        if "eliminate all weights" in hypothesis or "RNNs are faster" in hypothesis:
            return NLIScore(
                label=NLILabel.CONTRADICTION,
                entailment_prob=0.03,
                contradiction_prob=0.94,
            )
        return NLIScore(label=NLILabel.ENTAILMENT, entailment_prob=0.96)

    generator = OllamaGenerator(http_post_fn=fake_http_post)
    evaluator = ComparativeEvaluator(
        generator=generator,
        embed_fn=fake_embed,
        nli_scorer=fake_nli,
        eval_scorer=fake_nli,
    )

    pair_1 = evaluator.run_paired_trial(
        trial_id="trial_01",
        pdf_bytes=pdf_bytes,
        query="Summarize the Transformer and RAG papers.",
        model_name="llama3.1:8b-instruct-q4_K_M",
        top_k=2,
    )
    pair_2 = evaluator.run_paired_trial(
        trial_id="trial_02",
        pdf_bytes=pdf_bytes,
        query="Explain self-attention mechanisms.",
        model_name="llama3.1:8b-instruct-q4_K_M",
        top_k=2,
    )

    trial_a, trial_b = pair_1
    assert trial_a.mode == PipelineMode.BASELINE_A
    assert trial_b.mode == PipelineMode.VERIFIED_B
    assert trial_a.latencies.t_verify == 0.0
    assert trial_b.latencies.t_verify >= 0.0
    # Condition A has 1 TP and 1 FP -> FActScore = 0.5
    assert trial_a.atomic_factscore == 0.5
    # Condition B pruned the fabricated claim -> 1 TP, 1 TN, 0 FP -> FActScore = 1.0
    assert trial_b.atomic_factscore == 1.0
    assert "FakeAuthor" not in trial_b.output_summary

    stats = compute_suite_statistics([pair_1, pair_2])
    assert [s.metric_name for s in stats] == [
        "Factual Precision (FActScore)",
        "Entailment Consistency (NLI Score)",
        "Citation Accuracy (Precision/Recall)",
        "Computational Latency",
    ]
    assert [s.unit for s in stats] == ["%", "%", "%", "s"]
    factscore_stat = stats[0]
    assert factscore_stat.mean_baseline_a == 50.0
    assert factscore_stat.mean_verified_b == 100.0
    assert factscore_stat.mean_delta == 50.0
    assert factscore_stat.pct_error_reduction == 100.0
    assert trial_a.intrinsic_hallucinations == 1
    assert trial_a.intrinsic_hallucination_rate_pct == 50.0
    assert trial_b.intrinsic_hallucination_rate_pct == 0.0
    assert trial_b.extrinsic_hallucination_rate_pct == 0.0

    csv_path = tmp_path / "telemetry.csv"
    json_path = tmp_path / "summary.json"
    all_trials = [trial_a, trial_b, pair_2[0], pair_2[1]]
    export_telemetry_csv(all_trials, csv_path)
    export_summary_json(all_trials, stats, json_path)

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert rows[0]["trial_id"] == "trial_01"
    assert rows[0]["intrinsic_hallucination_rate_pct"] == "50.00"
    assert rows[1]["mode"] == "condition_b2_verified"
    assert rows[1]["factual_precision_pct"] == "100.00"

    summary_data = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(summary_data["trials"]) == 4
    assert len(summary_data["statistical_tests"]) == 4


def test_comparative_evaluator_context_manager_closes_generator() -> None:
    evaluator = ComparativeEvaluator()
    client = evaluator.generator.get_client()
    assert not client.is_closed

    with evaluator:
        assert not client.is_closed

    assert client.is_closed


def test_live_evaluator_defaults_to_independent_deberta_large_grader() -> None:
    """Table 4: live runs are graded by DeBERTa-v3-large; simulation never loads it."""
    from vrag.evaluator import _build_simulation_evaluator
    from vrag.verifier import independent_eval_nli_scorer

    with ComparativeEvaluator() as live:
        assert live.eval_scorer is independent_eval_nli_scorer
    with _build_simulation_evaluator() as sim:
        assert sim.eval_scorer is not None
        assert sim.eval_scorer is not independent_eval_nli_scorer


def test_trials_record_whether_they_came_from_the_simulator() -> None:
    """Simulator output must be distinguishable from live Ollama output in every trial."""
    from vrag.evaluator import _build_simulation_evaluator

    pdf_bytes = b"Vaswani et al. (2017) introduced the Transformer architecture."
    with _build_simulation_evaluator() as sim:
        sim_trials = sim.run_three_way_trial(
            trial_id="sim", pdf_bytes=pdf_bytes, query="Summarize.", model_name="qwen3:8b"
        )

    def fake_nli(_premise: str, _hypothesis: str) -> NLIScore:
        return NLIScore(label=NLILabel.ENTAILMENT, entailment_prob=0.95)

    live = ComparativeEvaluator(
        generator=OllamaGenerator(
            http_post_fn=lambda _u, p: (
                {"done": True}
                if p.get("keep_alive") == 0
                else {"response": "Vaswani et al. (2017) introduced attention [C1]."}
            )
        ),
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        nli_scorer=fake_nli,
        eval_scorer=fake_nli,
    )
    live_trials = live.run_three_way_trial(
        trial_id="live", pdf_bytes=pdf_bytes, query="Summarize.", model_name="qwen3:8b"
    )

    assert [t.simulated for t in sim_trials] == [True, True, True]
    assert [t.simulated for t in live_trials] == [False, False, False]


def test_telemetry_csv_labels_simulated_rows(tmp_path: Path) -> None:
    from dataclasses import replace

    from vrag.models import ConfusionMatrix, StageLatencies, TrialTelemetry

    live = TrialTelemetry(
        trial_id="live",
        pdf_sha256="deadbeef",
        prompt="Summarize.",
        model_name="qwen3:8b",
        mode=PipelineMode.BASELINE_A,
        latencies=StageLatencies(t_chunk=0.1, t_retrieve=0.1, t_generate=0.1, t_verify=0.0),
        atomic_factscore=0.5,
        entailment_consistency=0.5,
        citation_precision=0.0,
        citation_recall=0.0,
        confusion_matrix=ConfusionMatrix(tp=1, fp=1),
        peak_ram_mb=100.0,
        output_summary="Text.",
    )
    sim = replace(live, trial_id="sim", simulated=True)
    path = export_telemetry_csv([live, sim], tmp_path / "telemetry.csv")
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [(r["trial_id"], r["simulated"]) for r in rows] == [("live", "false"), ("sim", "true")]


def test_trial_telemetry_zero_denominator_rates_return_zero() -> None:
    from vrag.models import ConfusionMatrix, StageLatencies, TrialTelemetry

    empty_trial = TrialTelemetry(
        trial_id="zero_denom",
        pdf_sha256="deadbeef",
        prompt="Test prompt",
        model_name="llama3.1:8b-instruct-q4_K_M",
        mode=PipelineMode.VERIFIED_B,
        latencies=StageLatencies(t_chunk=0.1, t_retrieve=0.1, t_generate=0.1, t_verify=0.1),
        atomic_factscore=0.0,
        entailment_consistency=0.0,
        citation_precision=0.0,
        citation_recall=0.0,
        confusion_matrix=ConfusionMatrix(),
        peak_ram_mb=100.0,
        output_summary="",
    )
    assert empty_trial.hallucination_error_rate_pct == 0.0
    assert empty_trial.intrinsic_hallucination_rate_pct == 0.0
    assert empty_trial.extrinsic_hallucination_rate_pct == 0.0
    assert empty_trial.citation_accuracy_pct == 0.0


def test_three_way_trial_logs_b1_ablation_and_b2_pruning() -> None:
    from vrag.evaluator import _build_simulation_evaluator

    pdf_bytes = (
        b"Vaswani et al. (2017) introduced the Transformer architecture using self-attention. "
        b"Lewis et al. (2020) proposed Retrieval-Augmented Generation for factual grounding."
    )
    with _build_simulation_evaluator() as evaluator:
        t_a, t_b1, t_b2 = evaluator.run_three_way_trial(
            trial_id="ablation_01",
            pdf_bytes=pdf_bytes,
            query="Summarize the paper.",
            model_name="qwen3:8b",
        )
    assert t_a.mode == PipelineMode.BASELINE_A
    assert t_b1.mode == PipelineMode.ABLATION_B1
    assert t_b2.mode == PipelineMode.VERIFIED_B
    assert t_a.latencies.t_verify == 0.0
    assert t_b1.latencies.t_verify == 0.0
    assert t_b2.latencies.t_verify >= 0.0
    assert t_b1.draft_summary != ""
    assert t_b2.atomic_factscore > t_b1.atomic_factscore


def test_sequential_model_sweep_logs_a_b1_b2_for_every_document_and_model() -> None:
    """LAW 1 ablation mandate: B1 must be logged alongside A and B2 in benchmark sweeps."""
    from vrag.evaluator import _build_simulation_evaluator

    pdf_bytes = (
        b"Vaswani et al. (2017) introduced the Transformer architecture using self-attention. "
        b"Lewis et al. (2020) proposed Retrieval-Augmented Generation for factual grounding."
    )
    with _build_simulation_evaluator() as evaluator:
        groups = evaluator.run_sequential_model_sweep(
            documents=[("doc1", pdf_bytes, "Summarize the paper.")],
            models=("llama3.1:8b-instruct-q4_K_M", "qwen3:8b"),
        )
    assert len(groups) == 2
    for group in groups:
        assert [t.mode for t in group] == [
            PipelineMode.BASELINE_A,
            PipelineMode.ABLATION_B1,
            PipelineMode.VERIFIED_B,
        ]


def test_demo_telemetry_csv_logs_b1_ablation_rows(tmp_path: Path) -> None:
    from vrag.cli import main

    assert main(["--demo", "--output-dir", str(tmp_path)]) == 0
    with (tmp_path / "telemetry.csv").open(encoding="utf-8") as fh:
        modes = [row["mode"] for row in csv.DictReader(fh)]
    assert modes.count("condition_b1_pre_pruning") == 2
    assert modes.count("condition_a_baseline") == modes.count("condition_b2_verified") == 2


def test_sequential_model_sweep_caches_chunking_and_retrieval_across_models() -> None:
    import numpy as np

    from vrag.models import NLILabel, NLIScore

    embed_calls = 0

    def counting_embed(texts: list[str]) -> np.ndarray:
        nonlocal embed_calls
        embed_calls += 1
        vecs = np.ones((len(texts), 4), dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def fake_nli(_premise: str, _hypothesis: str) -> NLIScore:
        return NLIScore(
            label=NLILabel.ENTAILMENT,
            entailment_prob=0.95,
            neutral_prob=0.03,
            contradiction_prob=0.02,
        )

    generator = OllamaGenerator(
        http_post_fn=lambda _u, p: (
            {"done": True}
            if p.get("keep_alive") == 0
            else {"response": "Vaswani et al. (2017) proposed attention [C1]."}
        )
    )
    evaluator = ComparativeEvaluator(
        generator=generator,
        embed_fn=counting_embed,
        nli_scorer=fake_nli,
        eval_scorer=fake_nli,
    )
    pdf_bytes = (
        b"Vaswani et al. (2017) proposed the Transformer architecture. "
        b"Self-attention connects all positions efficiently."
    )
    evaluator.run_sequential_model_sweep(
        documents=[("doc1", pdf_bytes, "Summarize attention.")],
        models=("llama3.1:8b-instruct-q4_K_M", "qwen3:8b"),
        top_k=3,
    )
    calls_after_two_models = embed_calls

    # Running a single-model sweep on a fresh evaluator should make the exact same embed calls
    # because the second model in the 2-model sweep reuses cached chunks & retrieved passages.
    evaluator_single = ComparativeEvaluator(
        generator=OllamaGenerator(
            http_post_fn=lambda _u, p: (
                {"done": True}
                if p.get("keep_alive") == 0
                else {"response": "Vaswani et al. (2017) proposed attention [C1]."}
            )
        ),
        embed_fn=counting_embed,
        nli_scorer=fake_nli,
        eval_scorer=fake_nli,
    )
    embed_calls = 0
    evaluator_single.run_sequential_model_sweep(
        documents=[("doc1", pdf_bytes, "Summarize attention.")],
        models=("llama3.1:8b-instruct-q4_K_M",),
        top_k=3,
    )
    assert calls_after_two_models == embed_calls
    assert calls_after_two_models > 0


_GATE_PDF = (
    b"Vaswani et al. (2017) introduced the Transformer architecture. "
    b"Self-attention relates every position to every other position."
)


def _entailed(_premise: str, _hypothesis: str) -> NLIScore:
    return NLIScore(label=NLILabel.ENTAILMENT, entailment_prob=0.95)


def _flat_embed(texts: list[str]) -> list[list[float]]:
    return [[1.0, 0.0] for _ in texts]


def _llm(condition_a: str, condition_b: str) -> Any:
    def post(_url: str, payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("keep_alive") == 0:
            return {"done": True}
        is_b = "Semantic Context:" in str(payload.get("prompt", ""))
        return {"response": condition_b if is_b else condition_a}

    return post


def test_each_claim_is_graded_once_per_document_and_model() -> None:
    """B1 and B2 grade the same draft against the same chunks, so B2 reuses B1's verdicts."""
    graded: list[tuple[str, str]] = []

    def grader(premise: str, hypothesis: str) -> NLIScore:
        graded.append((premise, hypothesis))
        return _entailed(premise, hypothesis)

    draft = (
        "Vaswani et al. (2017) introduced the Transformer architecture [C1]. "
        "Self-attention relates every position to every other position [C1]."
    )
    evaluator = ComparativeEvaluator(
        generator=OllamaGenerator(http_post_fn=_llm(draft, draft)),
        embed_fn=_flat_embed,
        nli_scorer=_entailed,
        eval_scorer=grader,
    )
    _t_a, t_b1, t_b2 = evaluator.run_three_way_trial(
        trial_id="graded_once",
        pdf_bytes=_GATE_PDF,
        query="Summarize the paper.",
        model_name="qwen3:8b",
    )

    assert len(graded) == len(set(graded))
    assert [c.supported for c in t_b2.claim_audit] == [c.supported for c in t_b1.claim_audit]
    assert all(c.supported for c in t_b2.claim_audit)


@pytest.mark.parametrize("grader_kind", ["eval_scorer", "ground_truth_fn"])
def test_t_verify_times_the_gate_and_not_the_independent_grader(grader_kind: str) -> None:
    """The grader scores every condition for evaluation; only B2's gate is pipeline latency."""
    grader_seconds = 0.3
    b_claim = "Self-attention relates every position to every other position"
    graded: list[str] = []

    def slow_verdict(claim: str) -> bool:
        graded.append(claim)
        time.sleep(grader_seconds)
        return True

    def slow_grader(_premise: str, hypothesis: str) -> NLIScore:
        slow_verdict(hypothesis)
        return _entailed(_premise, hypothesis)

    evaluator = ComparativeEvaluator(
        generator=OllamaGenerator(
            http_post_fn=_llm(
                "Vaswani et al. (2017) introduced the Transformer architecture [C1].",
                f"{b_claim} [C1].",
            )
        ),
        embed_fn=_flat_embed,
        nli_scorer=_entailed,
        eval_scorer=slow_grader if grader_kind == "eval_scorer" else _entailed,
    )
    _t_a, t_b2 = evaluator.run_paired_trial(
        trial_id="gate_latency",
        pdf_bytes=_GATE_PDF,
        query="Summarize the paper.",
        model_name="qwen3:8b",
        ground_truth_fn=slow_verdict if grader_kind == "ground_truth_fn" else None,
    )

    assert any(b_claim in claim for claim in graded)  # B2 graded a claim A never made.
    assert 0.0 <= t_b2.latencies.t_verify < grader_seconds


def test_every_trial_group_generates_its_own_drafts() -> None:
    """Reuse stays within one A/B1/B2 group: a PDF uploaded twice is generated twice."""
    generations = 0

    def counting_llm(_url: str, payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal generations
        if payload.get("keep_alive") == 0:
            return {"done": True}
        generations += 1
        return {"response": "Vaswani et al. (2017) introduced the Transformer [C1]."}

    evaluator = ComparativeEvaluator(
        generator=OllamaGenerator(http_post_fn=counting_llm),
        embed_fn=_flat_embed,
        nli_scorer=_entailed,
        eval_scorer=_entailed,
    )
    groups = evaluator.run_sequential_model_sweep(
        documents=[
            ("upload_1", _GATE_PDF, "Summarize the paper."),
            ("upload_2", _GATE_PDF, "Summarize the paper."),
        ],
        models=("llama3.1:8b-instruct-q4_K_M",),
    )

    assert len(groups) == 2
    assert generations == 4  # A and B1 for each upload; B2 reuses its own group's B1 draft.


def test_on_trial_reports_each_condition_as_it_finishes() -> None:
    """The UI's progress counter hears about every trial, in sweep order, as it completes."""
    finished: list[tuple[str, PipelineMode]] = []
    evaluator = ComparativeEvaluator(
        generator=OllamaGenerator(
            http_post_fn=_llm(
                "Vaswani et al. (2017) introduced the Transformer [C1].",
                "Vaswani et al. (2017) introduced the Transformer [C1].",
            )
        ),
        embed_fn=_flat_embed,
        nli_scorer=_entailed,
        eval_scorer=_entailed,
    )
    evaluator.on_trial = lambda trial: finished.append((trial.trial_id, trial.mode))
    groups = evaluator.run_sequential_model_sweep(
        documents=[("doc", _GATE_PDF, "Summarize the paper.")],
        models=("llama3.1:8b-instruct-q4_K_M", "qwen3:8b"),
    )

    assert finished == [(t.trial_id, t.mode) for group in groups for t in group]
    assert len(finished) == 6
