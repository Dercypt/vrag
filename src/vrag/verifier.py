"""Deterministic NLI, citation, author & publication-year verification gate enforcing LAW 1."""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable
from typing import Any

from vrag.chunker import split_sentences
from vrag.models import (
    Chunk,
    ClaimVerificationResult,
    ConfusionMatrix,
    NLILabel,
    NLIScore,
    VerificationReport,
)

NLIScorerFn = Callable[[str, str], NLIScore]
GroundTruthFn = Callable[[str], bool]

# --- Citation & Claim Extraction ---

# Matches inline chunk citations like [C1], [Chunk_2], [Chunk 3], [C1, C2]
CHUNK_CITATION_PATTERN = re.compile(r"\[(C(?:hunk[_ ]?)?\d+(?:\s*,\s*C(?:hunk[_ ]?)?\d+)*)\]")

_NAME_TOKEN = r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ\-]+"
_YEAR_TOKEN = r"(?:19|20)\d{2}[a-z]?"

_NON_AUTHOR_WORDS: frozenset[str] = frozenset(
    {
        "In",
        "On",
        "At",
        "By",
        "For",
        "From",
        "During",
        "Since",
        "After",
        "Before",
        "Between",
        "Within",
        "Under",
        "Over",
        "Table",
        "Figure",
        "Appendix",
        "Chapter",
        "Section",
        "Equation",
        "Step",
        "Phase",
        "Part",
        "Objective",
        "Condition",
        "Mode",
        "Model",
        "Page",
        "Chunk",
        "Goal",
        "Type",
        "Stage",
    }
)

_PAREN_GROUP_PATTERN = re.compile(r"\(([^()]+)\)")
_PAREN_SEGMENT_PATTERN = re.compile(
    rf"^\s*({_NAME_TOKEN})(?:\s+et\s+al\.)?"
    rf"(?:\s*(?:&|and)\s*({_NAME_TOKEN}))?,\s*({_YEAR_TOKEN})\s*$"
)
_NARRATIVE_CITATION_PATTERN = re.compile(
    rf"\b({_NAME_TOKEN})(?:\s+et\s+al\.|\s+(?:&|and)\s+({_NAME_TOKEN}))?\s*\(({_YEAR_TOKEN})\)"
)

# Splits coordinated multi-claim compound sentences while keeping ordinary lists intact.
_COMPOUND_CLAUSE_SPLIT_PATTERN = re.compile(
    rf";\s+|,\s+(?:and|whereas|while|but)\s+"
    rf"(?={_NAME_TOKEN}\s+(?:\({_YEAR_TOKEN}|et\s+al\.|(?:and|&)\s+{_NAME_TOKEN}))"
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "by",
        "with",
        "that",
        "this",
        "is",
        "are",
        "was",
        "were",
        "via",
        "into",
        "from",
        "across",
        "et",
        "al",
        "their",
        "how",
        "it",
        "as",
        "at",
        "be",
    }
)
_WORD_RE = re.compile(r"[a-zà-öø-ÿ0-9]+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def content_tokens(text: str) -> set[str]:
    """Extract lowercase content words excluding short tokens and common stopwords."""
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1}


def numeric_tokens(text: str) -> set[str]:
    """Extract numeric literals so subtle figure distortions fail oracle matching."""
    return set(_NUMBER_RE.findall(text))


@functools.lru_cache(maxsize=1)
def _get_cached_spacy_nlp() -> Any | None:
    """Cache spaCy en_core_web_sm pipeline when installed locally, else return None."""
    try:
        import spacy  # type: ignore[import-untyped]

        return spacy.load("en_core_web_sm")
    except Exception:
        return None


def split_atomic_claims(text: str) -> list[str]:
    """Decompose text into sentences via spaCy (or pysbd fallback) and split compound claims."""
    nlp = _get_cached_spacy_nlp()
    if nlp is not None and text.strip():
        raw_sentences = [sent.text.strip() for sent in nlp(text).sents if sent.text.strip()]
    else:
        raw_sentences = split_sentences(text)

    atomic_claims: list[str] = []
    for sentence in raw_sentences:
        parts = [p.strip() for p in _COMPOUND_CLAUSE_SPLIT_PATTERN.split(sentence) if p.strip()]
        if len(parts) <= 1:
            atomic_claims.append(sentence)
            continue

        # Propagate trailing chunk tags (e.g. [C1]) to earlier split clauses lacking their own tag.
        trailing = extract_chunk_ids(parts[-1])
        tag_suffix = f" [{', '.join(trailing)}]" if trailing else ""
        for idx, clause in enumerate(parts):
            if idx < len(parts) - 1 and tag_suffix and not extract_chunk_ids(clause):
                clause = clause.rstrip(".!?") + tag_suffix + "."
            elif not clause.endswith((".", "!", "?")):
                clause += "."
            atomic_claims.append(clause)
    return atomic_claims


def extract_chunk_ids(sentence: str) -> tuple[str, ...]:
    """Extract unique cited chunk IDs (e.g. ('C1', 'C2')) in order of appearance."""
    found: dict[str, None] = {}
    for match in CHUNK_CITATION_PATTERN.finditer(sentence):
        for part in match.group(1).split(","):
            if cid := part.strip():
                found.setdefault(cid, None)
    return tuple(found)


def _append_match_authors(
    target: list[tuple[int, str, str]],
    match: re.Match[str],
    base_pos: int,
) -> None:
    year = match.group(3).strip()
    for g_idx in (1, 2):
        surname = (match.group(g_idx) or "").strip()
        if surname and surname not in _NON_AUTHOR_WORDS:
            target.append((base_pos + g_idx, surname, year))


def extract_author_year_citations(sentence: str) -> tuple[tuple[str, str], ...]:
    """Extract ordered (AuthorSurname, Year) pairs from parenthetical & narrative citations."""
    positioned: list[tuple[int, str, str]] = []

    for group_match in _PAREN_GROUP_PATTERN.finditer(sentence):
        offset = group_match.start()
        for segment in group_match.group(1).split(";"):
            if seg_match := _PAREN_SEGMENT_PATTERN.match(segment):
                _append_match_authors(positioned, seg_match, offset)
            offset += len(segment) + 1

    for nar_match in _NARRATIVE_CITATION_PATTERN.finditer(sentence):
        _append_match_authors(positioned, nar_match, nar_match.start())

    positioned.sort(key=lambda item: item[0])
    return tuple(dict.fromkeys((surname, year) for _, surname, year in positioned))


def extract_author_surnames(sentence: str) -> tuple[str, ...]:
    """Extract unique cited author surnames in order of appearance."""
    return tuple(dict.fromkeys(surname for surname, _ in extract_author_year_citations(sentence)))


# --- Local DeBERTa NLI Scorer ---


@functools.lru_cache(maxsize=1)
def _get_cached_deberta_cross_encoder(cls: Any) -> Any:
    """Cache cross-encoder/nli-deberta-v3-small singleton on CPU per PRINCIPLES.md."""
    return cls("cross-encoder/nli-deberta-v3-small", device="cpu")


@functools.lru_cache(maxsize=1)
def _get_cached_eval_deberta_cross_encoder(cls: Any) -> Any:
    """Cache independent evaluation grader MoritzLaurer/DeBERTa-v3-large on CPU (Table 4)."""
    return cls("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", device="cpu")


_DEFAULT_LABEL_ORDER = ("contradiction", "entailment", "neutral")


def _label_order(encoder: Any) -> tuple[str, ...]:
    """Return the model's logit order from its own config; the two thesis NLI models differ.

    Injected test encoders without a config use the runtime gate's order.
    """
    config = getattr(getattr(encoder, "model", None), "config", None)
    id2label = getattr(config, "id2label", None)
    if not id2label:
        return _DEFAULT_LABEL_ORDER
    order = tuple(str(id2label[key]).lower() for key in sorted(id2label, key=int))
    if sorted(order) != sorted(_DEFAULT_LABEL_ORDER):
        raise ValueError(f"Unrecognised NLI labels in model config: {order}")
    return order


def _nli_score_from_logits(logits: Any, order: tuple[str, ...]) -> NLIScore:
    max_logit = float(max(logits))
    exps = [math.exp(float(x) - max_logit) for x in logits]
    total = sum(exps)
    probs = {name: value / total for name, value in zip(order, exps)}
    entail_p = probs["entailment"]
    contra_p = probs["contradiction"]
    neutral_p = probs["neutral"]

    if entail_p >= contra_p and entail_p >= neutral_p:
        label = NLILabel.ENTAILMENT
    elif contra_p >= neutral_p:
        label = NLILabel.CONTRADICTION
    else:
        label = NLILabel.NEUTRAL

    return NLIScore(
        label=label,
        entailment_prob=entail_p,
        neutral_prob=neutral_p,
        contradiction_prob=contra_p,
    )


def _score_cross_encoder(encoder: Any, premise: str, hypothesis: str) -> NLIScore:
    """Convert raw NLI cross-encoder logits into a normalized NLIScore."""
    order = _label_order(encoder)
    return _nli_score_from_logits(encoder.predict([(premise, hypothesis)])[0], order)


def _score_cross_encoder_batch(encoder: Any, pairs: list[tuple[str, str]]) -> list[NLIScore]:
    """Score multiple (premise, hypothesis) pairs in one batch."""
    if not pairs:
        return []
    order = _label_order(encoder)
    return [_nli_score_from_logits(logits, order) for logits in encoder.predict(pairs)]


def default_deberta_nli_scorer(premise: str, hypothesis: str) -> NLIScore:
    """Score (premise, hypothesis) with local cross-encoder/nli-deberta-v3-small."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as err:
        raise ImportError(
            f"Failed to import cross-encoder / transformers: {err}. "
            "Ensure tokenizers and transformers versions are compatible "
            "(e.g., pip install 'tokenizers>=0.22.0,<=0.23.0' 'huggingface-hub>=0.34.0,<1.0' "
            "or pass an injectable nli_scorer / use Simulation Mode)."
        ) from err

    return _score_cross_encoder(
        _get_cached_deberta_cross_encoder(CrossEncoder), premise, hypothesis
    )


def independent_eval_nli_scorer(premise: str, hypothesis: str) -> NLIScore:
    """Score (premise, hypothesis) with independent offline DeBERTa-v3-large grader (Table 4)."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as err:
        raise ImportError(
            f"Failed to import cross-encoder / transformers: {err}. "
            "Pass an injectable eval_scorer or use Simulation Mode."
        ) from err

    return _score_cross_encoder(
        _get_cached_eval_deberta_cross_encoder(CrossEncoder), premise, hypothesis
    )


# --- Deterministic Verification Gate (LAW 1) ---


def _prune_reason_for_claim(
    *,
    citation_exists: bool,
    author_exists: bool,
    year_exists: bool,
    is_entailed: bool,
    nli_label: NLILabel,
) -> str | None:
    if not citation_exists:
        return "missing_or_invalid_chunk_citation"
    if not author_exists:
        return "fabricated_author_citation"
    if not year_exists:
        return "fabricated_year_citation"
    if not is_entailed:
        return f"unentailed_claim:{nli_label.value}"
    return None


def _independent_verdict(
    *,
    premise: str,
    hypothesis: str,
    author_exists: bool,
    year_exists: bool,
    ground_truth_fn: GroundTruthFn | None,
    eval_scorer: NLIScorerFn | None,
) -> bool | None:
    """Judge factual support with the one oracle/grader shared by A, B1 and B2 (LAW 1).

    Support is about the claim's content, so chunk-tag validity is not part of the verdict.
    Returns None when neither an oracle nor a grader is configured.
    """
    if ground_truth_fn is not None:
        return ground_truth_fn(hypothesis)
    if eval_scorer is None:
        return None
    if not (author_exists and year_exists and premise.strip() and hypothesis):
        return False
    return eval_scorer(premise, hypothesis).label == NLILabel.ENTAILMENT


def _verify_claims(
    summary: str,
    retrieved_chunks: list[Chunk],
    *,
    entailment_threshold: float,
    nli_scorer: NLIScorerFn | None,
    ground_truth_fn: GroundTruthFn | None,
    eval_scorer: NLIScorerFn | None,
    prune: bool,
) -> VerificationReport:
    """Shared verification pass for Condition A (unpruned) and Condition B (gated pruning)."""
    claims = split_atomic_claims(summary)
    if not claims:
        return VerificationReport(
            verified_summary="",
            claim_results=(),
            confusion_matrix=ConfusionMatrix(),
            atomic_factscore=0.0,
            citation_precision=0.0,
            citation_recall=0.0,
        )

    chunk_map = {c.chunk_id: c for c in retrieved_chunks}
    full_premise = " ".join(c.text for c in retrieved_chunks)

    prepared: list[dict[str, Any]] = []
    valid_pairs: list[tuple[str, str]] = []
    pair_indices: list[int] = []

    for idx, sentence in enumerate(claims):
        cited_ids = extract_chunk_ids(sentence)
        author_years = extract_author_year_citations(sentence)
        authors = tuple(dict.fromkeys(a for a, _ in author_years))
        years = tuple(dict.fromkeys(y for _, y in author_years))
        valid_ids = [cid for cid in cited_ids if cid in chunk_map]
        citation_exists = bool(cited_ids) and len(valid_ids) == len(cited_ids)

        use_valid = citation_exists if prune else bool(valid_ids)
        premise = " ".join(chunk_map[cid].text for cid in valid_ids) if use_valid else full_premise
        premise_lower = premise.lower()
        author_exists = all(a.lower() in premise_lower for a in authors)
        year_exists = all(y.lower() in premise_lower for y in years)
        hypothesis = CHUNK_CITATION_PATTERN.sub("", sentence).strip()

        prepared.append(
            {
                "sentence": sentence,
                "cited_ids": cited_ids,
                "authors": authors,
                "years": years,
                "valid_ids": valid_ids,
                "citation_exists": citation_exists,
                "premise": premise,
                "author_exists": author_exists,
                "year_exists": year_exists,
                "hypothesis": hypothesis,
            }
        )
        if premise.strip() and hypothesis:
            valid_pairs.append((premise, hypothesis))
            pair_indices.append(idx)

    nli_results: list[NLIScore] = [
        NLIScore(label=NLILabel.NEUTRAL, entailment_prob=0.0, neutral_prob=1.0) for _ in claims
    ]
    if valid_pairs:
        if nli_scorer is not None:
            scored = [nli_scorer(p, h) for p, h in valid_pairs]
        else:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as err:
                raise ImportError(
                    f"Failed to import cross-encoder / transformers: {err}. "
                    "Ensure tokenizers and transformers versions are compatible "
                    "(e.g., pip install 'tokenizers>=0.22.0,<=0.23.0' "
                    "'huggingface-hub>=0.34.0,<1.0' "
                    "or pass an injectable nli_scorer / use Simulation Mode)."
                ) from err
            encoder = _get_cached_deberta_cross_encoder(CrossEncoder)
            scored = _score_cross_encoder_batch(encoder, valid_pairs)

        for target_idx, score in zip(pair_indices, scored):
            nli_results[target_idx] = score

    claim_results: list[ClaimVerificationResult] = []
    surviving: list[str] = []
    tp = tn = fp = fn = 0
    intrinsic = extrinsic = entailed_cites = total_cites = claims_with_entailed_cite = 0

    for item, nli_result in zip(prepared, nli_results):
        sentence = item["sentence"]
        cited_ids = item["cited_ids"]
        authors = item["authors"]
        years = item["years"]
        valid_ids = item["valid_ids"]
        citation_exists = item["citation_exists"]
        premise = item["premise"]
        author_exists = item["author_exists"]
        year_exists = item["year_exists"]
        hypothesis = item["hypothesis"]

        is_entailed = (
            nli_result.label == NLILabel.ENTAILMENT
            and nli_result.entailment_prob >= entailment_threshold
        )
        verdict = _independent_verdict(
            premise=premise,
            hypothesis=hypothesis,
            author_exists=author_exists,
            year_exists=year_exists,
            ground_truth_fn=ground_truth_fn,
            eval_scorer=eval_scorer,
        )

        if prune:
            prune_reason = _prune_reason_for_claim(
                citation_exists=citation_exists,
                author_exists=author_exists,
                year_exists=year_exists,
                is_entailed=is_entailed,
                nli_label=nli_result.label,
            )
            survived = prune_reason is None
            supported = survived if verdict is None else verdict
            if survived:
                surviving.append(sentence)
                total_cites += len(cited_ids)
                if supported:
                    tp += 1
                    entailed_cites += len(valid_ids)
                    if valid_ids:
                        claims_with_entailed_cite += 1
                else:
                    fp += 1
                    if nli_result.label == NLILabel.CONTRADICTION:
                        intrinsic += 1
                    else:
                        extrinsic += 1
            elif supported:
                fn += 1
            else:
                tn += 1
        else:
            prune_reason = None
            survived = True
            total_cites += len(cited_ids)
            supported = (
                (is_entailed and author_exists and year_exists) if verdict is None else verdict
            )
            if supported:
                tp += 1
                if valid_ids:
                    entailed_cites += len(valid_ids)
                    claims_with_entailed_cite += 1
            else:
                fp += 1
                if nli_result.label == NLILabel.CONTRADICTION:
                    intrinsic += 1
                else:
                    extrinsic += 1

        claim_results.append(
            ClaimVerificationResult(
                sentence=sentence,
                cited_chunk_ids=cited_ids,
                extracted_authors=authors,
                nli_label=nli_result.label,
                entailment_score=nli_result.entailment_prob,
                citation_exists=citation_exists,
                author_exists=author_exists,
                survived=survived,
                prune_reason=prune_reason,
                extracted_years=years,
                year_exists=year_exists,
                supported=supported,
            )
        )

    survivor_count = len(surviving) if prune else len(claims)
    claims_req = (tp + fp + fn) if prune else len(claims)
    return VerificationReport(
        verified_summary=" ".join(surviving) if prune else summary.strip(),
        claim_results=tuple(claim_results),
        confusion_matrix=ConfusionMatrix(tp=tp, tn=tn, fp=fp, fn=fn),
        atomic_factscore=(tp / survivor_count) if survivor_count > 0 else 0.0,
        citation_precision=(entailed_cites / total_cites) if total_cites > 0 else 0.0,
        citation_recall=(claims_with_entailed_cite / claims_req) if claims_req > 0 else 0.0,
        intrinsic_hallucinations=intrinsic,
        extrinsic_hallucinations=extrinsic,
    )


def evaluate_unverified_summary(
    unverified_summary: str,
    retrieved_chunks: list[Chunk],
    entailment_threshold: float = 0.70,
    nli_scorer: NLIScorerFn | None = None,
    ground_truth_fn: GroundTruthFn | None = None,
    eval_scorer: NLIScorerFn | None = None,
) -> VerificationReport:
    """Evaluate Condition A / B1 (unpruned) to measure surviving hallucinations (FP)."""
    return _verify_claims(
        unverified_summary,
        retrieved_chunks,
        entailment_threshold=entailment_threshold,
        nli_scorer=nli_scorer,
        ground_truth_fn=ground_truth_fn,
        eval_scorer=eval_scorer,
        prune=False,
    )


def verify_and_prune_summary(
    generated_summary: str,
    retrieved_chunks: list[Chunk],
    entailment_threshold: float = 0.70,
    nli_scorer: NLIScorerFn | None = None,
    ground_truth_fn: GroundTruthFn | None = None,
    eval_scorer: NLIScorerFn | None = None,
) -> VerificationReport:
    """Enforce LAW 1: Verify every atomic claim and deterministically prune violations."""
    return _verify_claims(
        generated_summary,
        retrieved_chunks,
        entailment_threshold=entailment_threshold,
        nli_scorer=nli_scorer,
        ground_truth_fn=ground_truth_fn,
        eval_scorer=eval_scorer,
        prune=True,
    )
