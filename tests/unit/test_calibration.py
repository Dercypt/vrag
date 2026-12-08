"""SciFact threshold calibration (Table 4): pair building, gate scoring and threshold choice."""

from __future__ import annotations

import json
from pathlib import Path

from vrag.calibration import (
    CalibrationPair,
    best_threshold,
    gate_metrics,
    load_scifact_pairs,
)
from vrag.models import NLILabel, NLIScore


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _scifact_dir(tmp_path: Path) -> Path:
    _write_jsonl(
        tmp_path / "corpus.jsonl",
        [
            {"doc_id": 1, "title": "one", "abstract": ["A0.", "A1.", "A2."]},
            {"doc_id": 2, "title": "two", "abstract": ["B0.", "B1."]},
            {"doc_id": 3, "title": "held out", "abstract": ["C0."]},
        ],
    )
    _write_jsonl(
        tmp_path / "claims_dev.jsonl",
        [
            {
                "id": 10,
                "claim": "supported",
                "cited_doc_ids": [1],
                "evidence": {
                    "1": [
                        {"sentences": [2], "label": "SUPPORT"},
                        {"sentences": [0], "label": "SUPPORT"},
                    ]
                },
            },
            {"id": 11, "claim": "no evidence", "cited_doc_ids": [2], "evidence": {}},
            {"id": 12, "claim": "benchmark doc", "cited_doc_ids": [3], "evidence": {}},
        ],
    )
    return tmp_path


def test_pairs_use_rationales_and_hold_out_benchmark_documents(tmp_path: Path) -> None:
    pairs = load_scifact_pairs(_scifact_dir(tmp_path), exclude_doc_ids=frozenset({3}))

    assert pairs == [
        CalibrationPair(10, "A0. A2.", "supported", "SUPPORT"),
        CalibrationPair(11, "B0. B1.", "no evidence", "NEI"),
    ]


def test_pairs_can_use_the_whole_abstract_as_premise(tmp_path: Path) -> None:
    pairs = load_scifact_pairs(_scifact_dir(tmp_path), premise="abstract")

    assert pairs[0].premise == "A0. A1. A2."


def _score(label: NLILabel, entail: float) -> NLIScore:
    return NLIScore(label=label, entailment_prob=entail)


_PAIRS = [
    CalibrationPair(1, "p", "h1", "SUPPORT"),
    CalibrationPair(2, "p", "h2", "SUPPORT"),
    CalibrationPair(3, "p", "h3", "CONTRADICT"),
    CalibrationPair(4, "p", "h4", "NEI"),
]
_SCORES = [
    _score(NLILabel.ENTAILMENT, 0.95),
    _score(NLILabel.ENTAILMENT, 0.60),
    _score(NLILabel.CONTRADICTION, 0.10),
    _score(NLILabel.ENTAILMENT, 0.55),
]


def test_gate_metrics_apply_the_runtime_gate_rule() -> None:
    """A claim passes only if entailment is the top label and reaches the threshold."""
    metrics = gate_metrics(_PAIRS, _SCORES, 0.70)

    assert (metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]) == (1, 0, 1, 2)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5
    assert metrics["contradictions_rejected"] == 1.0


def test_best_threshold_maximises_f1_and_stays_near_the_current_value_on_ties() -> None:
    threshold, metrics = best_threshold(_PAIRS, _SCORES, current=0.70)

    # Every cutoff in (0.55, 0.60] accepts both supported claims and nothing else.
    assert threshold == 0.60
    assert metrics["f1"] == 1.0
