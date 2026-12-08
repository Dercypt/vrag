"""Immutable data contracts for the Verification-Driven RAG benchmarking harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# --- Experiment Constants & Enums ---

APPROVED_MODELS: tuple[str, ...] = (
    "llama3.1:8b-instruct-q4_K_M",
    "qwen3:8b",
)

# Table 4 deterministic decoding limits shared by every condition (LAW 3).
NUM_CTX: int = 4096
NUM_PREDICT: int = 300

# Uniform single summarization task core per Chapter 3 (pp. 72-75, Table 2).
STANDARDIZED_SUMMARIZATION_PROMPT: str = (
    "Write a concise 150-200 word academic summary covering the main objective, "
    "methodology, and key findings."
)


class NLILabel(str, Enum):
    """Natural Language Inference classification label."""

    ENTAILMENT = "entailment"
    NEUTRAL = "neutral"
    CONTRADICTION = "contradiction"


class PipelineMode(str, Enum):
    """Experimental condition identifier (Condition A, B1 Pre-Pruning, B2 Post-Pruning)."""

    BASELINE_A = "condition_a_baseline"
    ABLATION_B1 = "condition_b1_pre_pruning"
    VERIFIED_B = "condition_b2_verified"


# --- Document & Retrieval Contracts ---


@dataclass(frozen=True)
class PDFPage:
    """A single parsed page from an academic PDF document."""

    page_number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """A text segment extracted from an academic PDF."""

    chunk_id: str
    text: str
    page_number: int = 1


@dataclass(frozen=True)
class RetrievedPassage:
    """A chunk retrieved from the vector index with its similarity score."""

    chunk: Chunk
    score: float


# --- Verification & Telemetry Contracts ---


@dataclass(frozen=True)
class NLIScore:
    """Cross-encoder NLI score result for a (premise, hypothesis) pair."""

    label: NLILabel
    entailment_prob: float
    neutral_prob: float = 0.0
    contradiction_prob: float = 0.0


@dataclass(frozen=True)
class GroundTruthSpec:
    """Curated ground-truth claims, traps, and valid citations for benchmark evaluation."""

    supported_claims: tuple[str, ...] = ()
    intrinsic_traps: tuple[str, ...] = ()
    extrinsic_traps: tuple[str, ...] = ()
    valid_citations: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ClaimVerificationResult:
    """Audit record for a single atomic sentence evaluated in Condition B."""

    sentence: str
    cited_chunk_ids: tuple[str, ...]
    extracted_authors: tuple[str, ...]
    nli_label: NLILabel
    entailment_score: float
    citation_exists: bool
    author_exists: bool
    survived: bool
    prune_reason: str | None = None
    extracted_years: tuple[str, ...] = ()
    year_exists: bool = True
    # Independent grader/oracle verdict, as counted in the ConfusionMatrix (LAW 1 audit trail).
    supported: bool | None = None

    @property
    def hallucination_type(self) -> str | None:
        """LAW 5 taxonomy of an unsupported claim; None for a supported or ungraded claim.

        Intrinsic: the runtime NLI label contradicts the source. Extrinsic: unverifiable or
        fabricated.
        """
        if self.supported is not False:
            return None
        return "intrinsic" if self.nli_label == NLILabel.CONTRADICTION else "extrinsic"


@dataclass(frozen=True)
class ConfusionMatrix:
    """Verification gate confusion matrix (TP, TN, FP, FN)."""

    tp: int = 0
    tn: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def total(self) -> int:
        return self.tp + self.tn + self.fp + self.fn

    @property
    def entailment_consistency(self) -> float:
        """Chapter 3 (p. 96) classification accuracy: (TP + TN) / (TP + TN + FP + FN)."""
        denom = self.total
        return (self.tp + self.tn) / denom if denom > 0 else 0.0


@dataclass(frozen=True)
class VerificationReport:
    """Output of the Condition B2 deterministic verification gate."""

    verified_summary: str
    claim_results: tuple[ClaimVerificationResult, ...]
    confusion_matrix: ConfusionMatrix
    atomic_factscore: float
    citation_precision: float
    citation_recall: float
    intrinsic_hallucinations: int = 0
    extrinsic_hallucinations: int = 0


@dataclass(frozen=True)
class StageLatencies:
    """Per-stage execution timings in seconds (LAW 5)."""

    t_chunk: float
    t_retrieve: float
    t_generate: float
    t_verify: float = 0.0

    def __post_init__(self) -> None:
        # Enforce LAW 5: every stage timing must be >= 0.0 before telemetry export.
        for name, val in (
            ("t_chunk", self.t_chunk),
            ("t_retrieve", self.t_retrieve),
            ("t_generate", self.t_generate),
            ("t_verify", self.t_verify),
        ):
            if val < 0.0:
                raise ValueError(f"LAW 5 violation: {name} must be non-negative, got {val}")

    @property
    def total_seconds(self) -> float:
        return self.t_chunk + self.t_retrieve + self.t_generate + self.t_verify


@dataclass(frozen=True)
class TrialTelemetry:
    """Complete telemetry record for a single pipeline execution (Appendix D schema)."""

    trial_id: str
    pdf_sha256: str
    prompt: str
    model_name: str
    mode: PipelineMode
    latencies: StageLatencies
    atomic_factscore: float
    entailment_consistency: float
    citation_precision: float
    citation_recall: float
    confusion_matrix: ConfusionMatrix
    peak_ram_mb: float
    output_summary: str
    claim_audit: tuple[ClaimVerificationResult, ...] = field(default_factory=tuple)
    intrinsic_hallucinations: int = 0
    extrinsic_hallucinations: int = 0
    chunk_count: int = 0
    retrieved_chunk_ids: tuple[str, ...] = ()
    draft_summary: str = ""
    peak_vram_mb: float = 0.0
    # True when produced by the scripted offline simulator, never by live Ollama models.
    simulated: bool = False

    def _surviving_rate_pct(self, count: int) -> float:
        """Compute percentage share among surviving output claims (TP + FP)."""
        denom = self.confusion_matrix.tp + self.confusion_matrix.fp
        return (count / denom) * 100.0 if denom > 0 else 0.0

    @property
    def factual_precision_pct(self) -> float:
        """Metric 1: Factual Precision (FActScore) in percentage (0-100%)."""
        return self.atomic_factscore * 100.0

    @property
    def hallucination_error_rate_pct(self) -> float:
        """Overall hallucination error rate among surviving output claims (0-100%)."""
        return self._surviving_rate_pct(self.confusion_matrix.fp)

    @property
    def intrinsic_hallucination_rate_pct(self) -> float:
        """Intrinsic faithfulness contradiction rate among surviving output claims (0-100%)."""
        return self._surviving_rate_pct(self.intrinsic_hallucinations)

    @property
    def extrinsic_hallucination_rate_pct(self) -> float:
        """Extrinsic factuality/citation fabrication rate among surviving output claims (0-100%)."""
        return self._surviving_rate_pct(self.extrinsic_hallucinations)

    @property
    def entailment_consistency_pct(self) -> float:
        """Metric 2: Entailment Consistency (NLI Score) in percentage (0-100%)."""
        return self.entailment_consistency * 100.0

    @property
    def citation_precision_pct(self) -> float:
        """Citation Precision in percentage (0-100%)."""
        return self.citation_precision * 100.0

    @property
    def citation_recall_pct(self) -> float:
        """Citation Recall in percentage (0-100%)."""
        return self.citation_recall * 100.0

    @property
    def citation_accuracy_pct(self) -> float:
        """Metric 3: Citation Accuracy (F1 of Precision & Recall) in percentage (0-100%)."""
        denom = self.citation_precision + self.citation_recall
        if denom <= 0.0:
            return 0.0
        return ((2.0 * self.citation_precision * self.citation_recall) / denom) * 100.0

    @property
    def computational_latency_sec(self) -> float:
        """Metric 4: End-to-end Computational Latency in seconds."""
        return self.latencies.total_seconds
