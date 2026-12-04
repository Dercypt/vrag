"""Domain Law Invariant Tests enforcing LAWS.md."""

from __future__ import annotations

import pytest

from vrag.evaluator import run_paired_significance_test, verify_experimental_parity
from vrag.generator import OllamaGenerator, validate_offline_ollama_url
from vrag.models import (
    Chunk,
    ConfusionMatrix,
    NLILabel,
    NLIScore,
    PipelineMode,
    StageLatencies,
    TrialTelemetry,
)
from vrag.verifier import verify_and_prune_summary


@pytest.mark.law
def test_law1_prunes_unentailed_and_fabricated_citations_and_logs_confusion_matrix() -> None:
    """LAW 1: Condition B must deterministically prune unentailed or fabricated-citation claims."""
    retrieved_chunks = [
        Chunk(
            chunk_id="C1",
            text=(
                "Vaswani et al. (2017) introduced the Transformer architecture "
                "based solely on attention mechanisms."
            ),
            page_number=1,
        ),
        Chunk(
            chunk_id="C2",
            text=(
                "Lewis et al. (2020) proposed Retrieval-Augmented Generation (RAG) "
                "to ground sequence-to-sequence models on non-parametric memory."
            ),
            page_number=2,
        ),
    ]

    # Draft summary with 4 atomic sentences:
    # 1. Valid entailed claim + valid [C1] + valid author (Vaswani) -> SURVIVES (TP)
    # 2. Fabricated author (FakeAuthor, 2024) not in [C1] -> PRUNED (TN)
    # 3. Unentailed / Contradicted claim against [C2] -> PRUNED (TN)
    # 4. Missing / non-existent chunk citation [C99] -> PRUNED (TN)
    draft_summary = (
        "Vaswani et al. (2017) proposed the Transformer using attention mechanisms [C1]. "
        "According to (FakeAuthor, 2024), Transformers require recurrent layers [C1]. "
        "Lewis et al. (2020) proved that retrieval degrades factual accuracy [C2]. "
        "Quantum annealers replace vector databases in standard RAG [C99]."
    )

    def deterministic_nli_scorer(premise: str, hypothesis: str) -> NLIScore:
        if "degrades factual accuracy" in hypothesis:
            return NLIScore(
                label=NLILabel.CONTRADICTION,
                entailment_prob=0.05,
                contradiction_prob=0.90,
                neutral_prob=0.05,
            )
        return NLIScore(
            label=NLILabel.ENTAILMENT,
            entailment_prob=0.94,
            contradiction_prob=0.02,
            neutral_prob=0.04,
        )

    report = verify_and_prune_summary(
        generated_summary=draft_summary,
        retrieved_chunks=retrieved_chunks,
        entailment_threshold=0.70,
        nli_scorer=deterministic_nli_scorer,
    )

    # Only sentence 1 is allowed to survive in the final Condition B summary
    assert (
        report.verified_summary
        == "Vaswani et al. (2017) proposed the Transformer using attention mechanisms [C1]."
    )
    assert "FakeAuthor" not in report.verified_summary
    assert "degrades factual accuracy" not in report.verified_summary
    assert "Quantum annealers" not in report.verified_summary

    # Confusion matrix must log 1 TP (retained valid claim) and 3 TN (pruned invalid claims), 0 FP
    assert report.confusion_matrix == ConfusionMatrix(tp=1, tn=3, fp=0, fn=0)
    assert report.confusion_matrix.entailment_consistency == 1.0
    assert report.atomic_factscore == 1.0

    # Verify individual audit reasons
    reasons = [r.prune_reason for r in report.claim_results]
    assert reasons == [
        None,
        "fabricated_author_citation",
        "unentailed_claim:contradiction",
        "missing_or_invalid_chunk_citation",
    ]


@pytest.mark.law
def test_law2_strict_offline_loopback_enforcement() -> None:
    """LAW 2: External or paid LLM API endpoints must be rejected immediately."""
    assert validate_offline_ollama_url("http://localhost:11434") == "http://localhost:11434"
    assert validate_offline_ollama_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"

    with pytest.raises(ValueError, match="LAW 2 violation"):
        validate_offline_ollama_url("https://api.openai.com/v1")

    with pytest.raises(ValueError, match="LAW 2 violation"):
        OllamaGenerator(base_url="https://remote-llm.example.com")


@pytest.mark.law
def test_law3_experimental_parity_enforcement() -> None:
    """LAW 3: Condition A and Condition B must share identical PDF SHA-256, prompt, and model."""
    base_latencies = StageLatencies(t_chunk=0.1, t_retrieve=0.1, t_generate=1.2, t_verify=0.0)
    ver_latencies = StageLatencies(t_chunk=0.2, t_retrieve=0.1, t_generate=1.3, t_verify=0.4)

    trial_a = TrialTelemetry(
        trial_id="t1",
        pdf_sha256="abc123sha",
        prompt="Summarize the methodology.",
        model_name="llama3.1:8b-instruct-q4_K_M",
        mode=PipelineMode.BASELINE_A,
        latencies=base_latencies,
        atomic_factscore=0.65,
        entailment_consistency=0.65,
        citation_precision=0.0,
        citation_recall=0.0,
        confusion_matrix=ConfusionMatrix(),
        peak_ram_mb=4200.0,
        output_summary="Unverified baseline text.",
    )
    trial_b = TrialTelemetry(
        trial_id="t1",
        pdf_sha256="abc123sha",
        prompt="Summarize the methodology.",
        model_name="llama3.1:8b-instruct-q4_K_M",
        mode=PipelineMode.VERIFIED_B,
        latencies=ver_latencies,
        atomic_factscore=1.0,
        entailment_consistency=1.0,
        citation_precision=1.0,
        citation_recall=0.5,
        confusion_matrix=ConfusionMatrix(tp=2, tn=1, fp=0, fn=0),
        peak_ram_mb=4350.0,
        output_summary="Verified summary [C1].",
    )

    verify_experimental_parity(trial_a, trial_b)

    mismatched_pdf_b = TrialTelemetry(**{**trial_b.__dict__, "pdf_sha256": "different_sha"})
    with pytest.raises(ValueError, match="LAW 3 violation: PDF SHA-256 mismatch"):
        verify_experimental_parity(trial_a, mismatched_pdf_b)


@pytest.mark.law
def test_law4_sequential_single_model_unload() -> None:
    """LAW 4: Transitioning between the two approved 8B models must unload the previous model."""
    from vrag.models import APPROVED_MODELS

    assert len(APPROVED_MODELS) == 2
    assert "llama3.1:8b-instruct-q4_K_M" in APPROVED_MODELS
    assert "qwen3:8b" in APPROVED_MODELS

    gen = OllamaGenerator()
    gen.ensure_single_model_loaded("llama3.1:8b-instruct-q4_K_M")
    assert gen.active_model == "llama3.1:8b-instruct-q4_K_M"
    assert gen.unload_history == []

    # Switching to Qwen3-8B must automatically unload Llama 3.1
    gen.ensure_single_model_loaded("qwen3:8b")
    assert gen.active_model == "qwen3:8b"
    assert gen.unload_history == ["llama3.1:8b-instruct-q4_K_M"]


@pytest.mark.law
def test_law5_telemetry_and_paired_ttest_completeness() -> None:
    """LAW 5: Latencies must be non-negative and paired t-tests require valid paired arrays."""
    with pytest.raises(ValueError, match="LAW 5 violation"):
        StageLatencies(t_chunk=-0.01, t_retrieve=0.1, t_generate=1.0, t_verify=0.0)

    stat_res = run_paired_significance_test(
        metric_name="Factual Precision (FActScore)",
        baseline_scores=[60.0, 62.0, 58.0, 64.0, 61.0],
        verified_scores=[92.0, 95.0, 90.0, 96.0, 94.0],
    )
    assert stat_res.mean_delta > 30.0
    assert stat_res.std_delta > 0.0
    assert stat_res.pct_error_reduction > 80.0
    assert stat_res.normality_pvalue is not None
    assert 0.0 <= stat_res.t_pvalue < 0.001


@pytest.mark.law
def test_law1_catches_narrative_citations_and_fabricated_years_from_manuscript_fig24() -> None:
    """LAW 1: Gate must catch single/dual narrative citations (Fig. 2.4) and wrong years."""
    chunks = [
        Chunk(
            chunk_id="C1",
            text=(
                "Quitaleg and Ramos (2025) evaluated 120 college modules "
                "and found a 62% baseline error rate."
            ),
            page_number=1,
        )
    ]
    draft = (
        "Quitaleg and Ramos (2025) tested 120 modules, finding a 62% error rate [C1]. "
        "Furthermore, Paningbatan (2024) proved that cloud GPUs eliminate all errors [C1]. "
        "Quitaleg and Ramos (2019) reported identical findings in earlier trials [C1]."
    )

    report = verify_and_prune_summary(
        generated_summary=draft,
        retrieved_chunks=chunks,
        entailment_threshold=0.70,
        nli_scorer=lambda _p, _h: NLIScore(label=NLILabel.ENTAILMENT, entailment_prob=0.95),
    )

    assert (
        report.verified_summary
        == "Quitaleg and Ramos (2025) tested 120 modules, finding a 62% error rate [C1]."
    )
    assert [r.prune_reason for r in report.claim_results] == [
        None,
        "fabricated_author_citation",
        "fabricated_year_citation",
    ]


@pytest.mark.law
def test_law1_and_law5_ground_truth_oracle_and_chapter3_equations() -> None:
    """LAW 1 & LAW 5: Ground-truth oracle enables real TP/TN/FP/FN and Chapter 3 equations."""
    chunks = [
        Chunk(
            chunk_id="C1",
            text="Vaswani et al. (2017) introduced the Transformer architecture.",
            page_number=1,
        )
    ]
    # 4 claims in Condition B draft:
    # 1. Gate keeps + Ground truth TRUE  -> TP
    # 2. Gate prunes + Ground truth FALSE -> TN
    # 3. Gate keeps + Ground truth FALSE -> FP (subtle NLI false positive caught by oracle)
    # 4. Gate prunes (missing [C1]) + Ground truth TRUE -> FN (valid fact over-pruned by gate)
    draft = (
        "Vaswani et al. (2017) introduced the Transformer architecture [C1]. "
        "Paningbatan (2024) proved cloud GPUs eliminate all errors [C1]. "
        "Vaswani et al. (2017) trained exclusively on 100 billion audio tokens [C1]. "
        "Attention mechanisms compute token representations without recurrence."
    )

    def imperfect_nli(_premise: str, _hypothesis: str) -> NLIScore:
        return NLIScore(label=NLILabel.ENTAILMENT, entailment_prob=0.90)

    def ground_truth_oracle(claim: str) -> bool:
        return "introduced the Transformer architecture" in claim or "without recurrence" in claim

    report = verify_and_prune_summary(
        generated_summary=draft,
        retrieved_chunks=chunks,
        entailment_threshold=0.70,
        nli_scorer=imperfect_nli,
        ground_truth_fn=ground_truth_oracle,
    )

    assert report.confusion_matrix == ConfusionMatrix(tp=1, tn=1, fp=1, fn=1)
    # Chapter 3 p. 53: Entailment Consistency = (TP + TN) / (TP + TN + FP + FN) = 2 / 4 = 0.5
    assert report.confusion_matrix.entailment_consistency == pytest.approx(0.5)
    # Chapter 3 p. 52: FActScore = supported surviving / total surviving = 1 / 2 = 0.5
    assert report.atomic_factscore == pytest.approx(0.5)
    # Chapter 3 p. 53: Citation Precision = 1 entailed citation / 2 surviving citations = 0.5
    assert report.citation_precision == pytest.approx(0.5)
    # Chapter 3 p. 53: Citation Recall = 1 entailed cited claim / (tp + fp + fn = 3) = 1/3
    assert report.citation_recall == pytest.approx(1.0 / 3.0)


@pytest.mark.law
def test_law3_every_condition_decodes_with_table4_limits() -> None:
    """LAW 3: A, B1 and B2 must all decode with Table 4 settings (num_ctx 4096, num_predict 300)."""
    from typing import Any

    from vrag.models import NUM_CTX, NUM_PREDICT, RetrievedPassage

    assert (NUM_CTX, NUM_PREDICT) == (4096, 300)

    sent: list[dict[str, Any]] = []

    def record(_url: str, payload: dict[str, Any]) -> dict[str, Any]:
        sent.append(payload)
        return {"response": "Recorded.", "done": True}

    gen = OllamaGenerator(http_post_fn=record)
    passages = [RetrievedPassage(chunk=Chunk(chunk_id="C1", text="Source text."), score=1.0)]
    for mode in PipelineMode:
        gen.generate(
            model_name="llama3.1:8b-instruct-q4_K_M",
            query="Summarize the paper.",
            passages=passages,
            mode=mode,
        )

    options = [p["options"] for p in sent if "options" in p]
    assert len(options) == len(PipelineMode)
    assert all(
        o == {"temperature": 0.0, "seed": 42, "num_ctx": 4096, "num_predict": 300} for o in options
    )


@pytest.mark.law
@pytest.mark.xfail(strict=True, reason="Condition A ignores eval_scorer; B2 grader needs [C#] tags")
def test_law1_conditions_share_one_independent_grader() -> None:
    """LAW 1: A/B1 and B2 must be scored by the same independent grader, never the runtime gate."""
    from vrag.verifier import evaluate_unverified_summary

    chunks = [
        Chunk(
            chunk_id="C1",
            text="Vaswani et al. (2017) introduced the Transformer architecture.",
        )
    ]
    # 1. Grader entails                                  -> A: TP, B2: kept   -> TP
    # 2. Runtime gate entails, grader rejects            -> A: FP, B2: kept   -> FP
    # 3. Grader entails but no [C#] tag (gate prunes it) -> A: TP, B2: pruned -> FN
    draft = (
        "Vaswani et al. (2017) introduced the Transformer architecture [C1]. "
        "The Transformer relies on recurrent layers [C1]. "
        "Transformers were introduced by Vaswani (2017)."
    )

    def runtime_gate(_premise: str, _hypothesis: str) -> NLIScore:
        return NLIScore(label=NLILabel.ENTAILMENT, entailment_prob=0.95)

    def independent_grader(_premise: str, hypothesis: str) -> NLIScore:
        if "recurrent" in hypothesis:
            return NLIScore(label=NLILabel.NEUTRAL, entailment_prob=0.10, neutral_prob=0.90)
        return NLIScore(label=NLILabel.ENTAILMENT, entailment_prob=0.90)

    report_a = evaluate_unverified_summary(
        draft, chunks, nli_scorer=runtime_gate, eval_scorer=independent_grader
    )
    report_b2 = verify_and_prune_summary(
        draft, chunks, nli_scorer=runtime_gate, eval_scorer=independent_grader
    )

    assert report_a.confusion_matrix == ConfusionMatrix(tp=2, fp=1)
    assert report_b2.confusion_matrix == ConfusionMatrix(tp=1, fp=1, fn=1)
    # Same judge: claims A counts as supported are exactly B2's kept (TP) + wrongly pruned (FN).
    cm_a, cm_b2 = report_a.confusion_matrix, report_b2.confusion_matrix
    assert cm_a.tp == cm_b2.tp + cm_b2.fn
    assert cm_a.fp == cm_b2.fp + cm_b2.tn
