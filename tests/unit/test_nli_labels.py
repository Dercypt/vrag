"""The two NLI models order their output labels differently; each must be read by its own config."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vrag.models import NLILabel
from vrag.verifier import _score_cross_encoder, _score_cross_encoder_batch

# Label orders as published in each checkpoint's config.json.
_GATE_ORDER = {0: "contradiction", 1: "entailment", 2: "neutral"}  # nli-deberta-v3-small
_GRADER_ORDER = {0: "entailment", 1: "neutral", 2: "contradiction"}  # DeBERTa-v3-large


class _FakeEncoder:
    def __init__(self, id2label: dict[int, str], hot: str) -> None:
        self.model = SimpleNamespace(config=SimpleNamespace(id2label=id2label))
        self._logits = [8.0 if id2label[i].lower() == hot else -4.0 for i in range(3)]

    def predict(self, pairs: list[tuple[str, str]]) -> list[list[float]]:
        return [self._logits for _ in pairs]


@pytest.mark.parametrize("order", [_GATE_ORDER, _GRADER_ORDER], ids=["gate", "grader"])
@pytest.mark.parametrize("truth", ["entailment", "neutral", "contradiction"])
def test_each_models_own_label_order_is_respected(order: dict[int, str], truth: str) -> None:
    encoder = _FakeEncoder(order, truth)
    single = _score_cross_encoder(encoder, "premise", "hypothesis")
    (batched,) = _score_cross_encoder_batch(encoder, [("premise", "hypothesis")])

    for score in (single, batched):
        assert score.label == NLILabel(truth)
        assert getattr(score, f"{truth}_prob") > 0.99


def test_unrecognised_labels_fail_loudly() -> None:
    """A checkpoint with LABEL_0-style names must not be graded on a guess."""
    encoder = _FakeEncoder({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}, "label_0")
    with pytest.raises(ValueError, match="NLI labels"):
        _score_cross_encoder(encoder, "premise", "hypothesis")
