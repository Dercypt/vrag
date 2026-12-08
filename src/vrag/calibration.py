"""Calibrate the runtime NLI gate's cutoff on SciFact claim-rationale pairs (Table 4).

Reads a local copy of the SciFact release (`corpus.jsonl`, `claims_dev.jsonl`) and reports the
cutoff with the highest F1. It only reports: changing the pipeline default is a separate,
approved step (PRINCIPLES.md, experimental constants).

    python -m vrag.calibration --data data/scifact_release/data
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vrag.models import NLILabel, NLIScore
from vrag.verifier import NLIScorerFn, default_deberta_nli_scorer

_CURRENT_THRESHOLD = 0.70


@dataclass(frozen=True)
class CalibrationPair:
    """One SciFact (premise, claim) pair with its gold label: SUPPORT, CONTRADICT or NEI."""

    claim_id: int
    premise: str
    claim: str
    label: str


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_scifact_pairs(
    data_dir: Path | str,
    split: str = "dev",
    premise: str = "rationale",
    exclude_doc_ids: frozenset[int] = frozenset(),
) -> list[CalibrationPair]:
    """Build pairs from one split, skipping claims that cite any excluded (benchmark) document.

    `premise="rationale"` uses the annotated evidence sentences; `"abstract"` the whole abstract,
    which is closer in length to the chunks the gate sees at run time. Claims without evidence
    (NEI) always use the abstract of each cited document.
    """
    if premise not in ("rationale", "abstract"):
        raise ValueError("premise must be 'rationale' or 'abstract'")
    base = Path(data_dir)
    abstracts = {int(d["doc_id"]): d["abstract"] for d in _read_jsonl(base / "corpus.jsonl")}

    pairs: list[CalibrationPair] = []
    for row in _read_jsonl(base / f"claims_{split}.jsonl"):
        evidence = row.get("evidence") or {}
        cited = [int(x) for x in row.get("cited_doc_ids", [])]
        if exclude_doc_ids & {*cited, *(int(x) for x in evidence)}:
            continue
        if not evidence:
            pairs.extend(
                CalibrationPair(row["id"], " ".join(abstracts[doc]), row["claim"], "NEI")
                for doc in cited
            )
            continue
        for doc_id, rationales in evidence.items():
            sentences = abstracts[int(doc_id)]
            if premise == "rationale":
                picked = sorted({i for r in rationales for i in r["sentences"]})
                sentences = [sentences[i] for i in picked]
            pairs.append(
                CalibrationPair(
                    row["id"], " ".join(sentences), row["claim"], str(rationales[0]["label"])
                )
            )
    return pairs


def gate_metrics(
    pairs: Sequence[CalibrationPair], scores: Sequence[NLIScore], threshold: float
) -> dict[str, float]:
    """Score the gate rule (top label entailment and prob >= threshold); SUPPORT is positive."""
    if len(pairs) != len(scores):
        raise ValueError("pairs and scores must have the same length")
    tp = fp = fn = tn = contradictions = contradictions_rejected = 0
    for pair, score in zip(pairs, scores):
        passed = score.label == NLILabel.ENTAILMENT and score.entailment_prob >= threshold
        supported = pair.label == "SUPPORT"
        tp += passed and supported
        fp += passed and not supported
        fn += not passed and supported
        tn += not passed and not supported
        if pair.label == "CONTRADICT":
            contradictions += 1
            contradictions_rejected += not passed
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "contradictions_rejected": (
            contradictions_rejected / contradictions if contradictions else 0.0
        ),
    }


def best_threshold(
    pairs: Sequence[CalibrationPair],
    scores: Sequence[NLIScore],
    current: float = _CURRENT_THRESHOLD,
) -> tuple[float, dict[str, float]]:
    """Return the cutoff (steps of 0.01) with the highest F1; ties go nearest to `current`."""
    results = [(i / 100, gate_metrics(pairs, scores, i / 100)) for i in range(1, 100)]
    top = max(metrics["f1"] for _, metrics in results)
    return min(
        (item for item in results if item[1]["f1"] >= top - 1e-12),
        key=lambda item: abs(item[0] - current),
    )


def calibrate(
    data_dir: Path | str,
    exclude_doc_ids: frozenset[int],
    scorer: NLIScorerFn = default_deberta_nli_scorer,
) -> dict[str, Any]:
    """Calibrate on the held-out dev split, once per premise style."""
    report: dict[str, Any] = {
        "split": "dev",
        "current_threshold": _CURRENT_THRESHOLD,
        "excluded_doc_ids": sorted(exclude_doc_ids),
        "premise": {},
    }
    for style in ("rationale", "abstract"):
        pairs = load_scifact_pairs(data_dir, premise=style, exclude_doc_ids=exclude_doc_ids)
        scores = [scorer(pair.premise, pair.claim) for pair in pairs]
        threshold, metrics = best_threshold(pairs, scores)
        report["premise"][style] = {
            "pairs": len(pairs),
            "label_counts": {
                label: sum(p.label == label for p in pairs)
                for label in ("SUPPORT", "CONTRADICT", "NEI")
            },
            "best_threshold": threshold,
            "at_best": metrics,
            "at_current": gate_metrics(pairs, scores, _CURRENT_THRESHOLD),
        }
    return report


def _benchmark_doc_ids(corpus_dir: Path) -> frozenset[int]:
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    names = (str(doc["pdf_filename"]) for doc in manifest["documents"])
    return frozenset(
        int(match.group(1))
        for match in (re.fullmatch(r"scifact_\d+_(\d+)\.pdf", name) for name in names)
        if match
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="Directory holding the SciFact JSONL files.")
    parser.add_argument("--corpus", default="data/benchmark_corpus")
    parser.add_argument("--out", default="outputs/calibration/scifact_threshold.json")
    args = parser.parse_args(argv)

    report = calibrate(args.data, _benchmark_doc_ids(Path(args.corpus)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
