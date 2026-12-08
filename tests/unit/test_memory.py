"""Memory telemetry: the model process is counted, and the reading is a real peak."""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace
from typing import Any

import pytest

import vrag.evaluator as evaluator_module
from vrag.evaluator import ComparativeEvaluator, get_peak_ram_mb, get_peak_vram_mb
from vrag.generator import OllamaGenerator, loaded_model_vram_bytes
from vrag.models import NLILabel, NLIScore

_MIB = 1024 * 1024


class _FakeProc:
    def __init__(self, pid: int, ppid: int, name: str, rss_mb: int) -> None:
        self.info = {"pid": pid, "ppid": ppid, "name": name}
        self._rss = rss_mb * _MIB

    def memory_info(self) -> SimpleNamespace:
        return SimpleNamespace(rss=self._rss)


def test_peak_ram_counts_the_model_runner_ollama_spawns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ollama holds the weights in a child named `llama-server`, which must be counted."""
    others = [
        _FakeProc(10, 1, "Ollama", 20),
        _FakeProc(11, 10, "ollama", 10),
        _FakeProc(12, 11, "llama-server", 4500),
        _FakeProc(13, 1, "Google Chrome", 900),
        _FakeProc(14, 13, "llama-server", 700),  # not Ollama's child
    ]
    fake_psutil = SimpleNamespace(
        Process=lambda pid: _FakeProc(pid, 1, "Python", 100),
        process_iter=lambda _attrs: iter(others),
    )
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)

    assert get_peak_ram_mb() == 100 + 20 + 10 + 4500


def test_loaded_model_vram_sums_ollama_ps() -> None:
    reply = {"models": [{"size_vram": 3 * _MIB}, {"size_vram": 2 * _MIB}]}
    assert loaded_model_vram_bytes(http_get_fn=lambda _url: reply) == 5 * _MIB


def test_loaded_model_vram_is_none_when_ollama_is_unreachable() -> None:
    def refuse(_url: str) -> dict[str, Any]:
        raise ConnectionError("refused")

    assert loaded_model_vram_bytes(http_get_fn=refuse) is None


def test_loaded_model_vram_refuses_non_loopback_hosts() -> None:
    with pytest.raises(ValueError, match="LAW 2"):
        loaded_model_vram_bytes(base_url="http://example.com:11434")


def test_peak_vram_is_the_models_share_not_the_whole_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CPU-only model reads 0 even if other programs are using a GPU."""
    monkeypatch.setattr(evaluator_module, "loaded_model_vram_bytes", lambda: 0)
    monkeypatch.setattr(evaluator_module.subprocess, "check_output", lambda *_a, **_k: "1234\n")
    assert get_peak_vram_mb() == 0.0


def test_peak_vram_falls_back_to_nvidia_smi_without_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evaluator_module, "loaded_model_vram_bytes", lambda: None)
    monkeypatch.setattr(evaluator_module.subprocess, "check_output", lambda *_a, **_k: "1234\n")
    assert get_peak_vram_mb() == 1234.0


def test_trial_memory_is_the_peak_during_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reading after a trial finishes is low; the telemetry must keep the high one.

    B2 gates B1's draft without generating again, so it carries B1's generation peak.
    """
    reading = {"mb": 200.0}
    monkeypatch.setattr(evaluator_module, "get_peak_ram_mb", lambda: reading["mb"])
    monkeypatch.setattr(evaluator_module, "get_peak_vram_mb", lambda: reading["mb"] / 10)
    monkeypatch.setattr(evaluator_module, "_MEMORY_SAMPLE_INTERVAL_S", 0.005)

    def spiking_post(_url: str, payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("keep_alive") == 0:
            return {"done": True}
        reading["mb"] = 5000.0
        time.sleep(0.1)
        reading["mb"] = 200.0
        return {"response": "Vaswani et al. (2017) introduced attention [C1]."}

    def fake_nli(_premise: str, _hypothesis: str) -> NLIScore:
        return NLIScore(label=NLILabel.ENTAILMENT, entailment_prob=0.95)

    evaluator = ComparativeEvaluator(
        generator=OllamaGenerator(http_post_fn=spiking_post),
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        nli_scorer=fake_nli,
        eval_scorer=fake_nli,
    )
    trials = evaluator.run_three_way_trial(
        trial_id="peak",
        pdf_bytes=b"Vaswani et al. (2017) introduced attention.",
        query="Summarize.",
        model_name="qwen3:8b",
    )

    assert [t.peak_ram_mb for t in trials] == [5000.0, 5000.0, 5000.0]
    assert [t.peak_vram_mb for t in trials] == [500.0, 500.0, 500.0]
