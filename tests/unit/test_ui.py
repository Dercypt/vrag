"""Unit tests for the zero-dependency local web UI server."""

from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from vrag.cli import main
from vrag.generator import OllamaHealthReport
from vrag.ui import create_ui_server


def test_create_ui_server_rejects_non_loopback_host(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="loopback"):
        create_ui_server(host="0.0.0.0", port=0, output_dir=tmp_path)


def test_ui_server_serves_html_and_health_and_runs_benchmark(
    tmp_path: Path,
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    import vrag.ui

    monkeypatch.setattr(
        vrag.ui,
        "diagnose_ollama",
        lambda: OllamaHealthReport(
            is_online=True,
            base_url="http://localhost:11434",
            installed_models=("llama3.1:8b-instruct-q4_K_M", "qwen3:8b"),
            missing_approved_models=(),
            message="Ready",
            troubleshooting_steps=(),
        ),
    )

    server = create_ui_server(host="127.0.0.1", port=0, output_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. GET / returns self-contained HTML without external CDN links
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "vrag" in html
            assert "Combined Dataset Comparison" in html
            assert "https://" not in html
            assert "http://" not in html

        # 2. GET /api/health returns Ollama diagnostics
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["is_online"] is True
            assert health["ready"] is True

        # 3. POST /api/benchmark runs benchmark and exports CSV/JSON
        sample_pdf = (
            b"Bang et al. (2025) evaluated 8B models on HalluLens.\f"
            b"Qian et al. (2025) introduced VeriCite for NLI claim pruning."
        )
        payload = json.dumps(
            {
                "pdf_name": "uploaded_test.pdf",
                "pdf_base64": base64.b64encode(sample_pdf).decode("ascii"),
                "query": "Summarize the key findings.",
                "mode": "simulation",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/benchmark",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["simulation_mode"] is True
            # 1 PDF x 2 models x 3 conditions (A, B1, B2)
            assert len(data["trials"]) == 6
            assert len(data["statistical_tests"]) == 4

        assert (tmp_path / "telemetry.csv").exists()
        assert (tmp_path / "summary.json").exists()

        # 4. GET /api/export/csv and /api/export/json serve exported files
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/export/csv", timeout=5) as resp:
            assert resp.status == 200
            assert "model_name" in resp.read().decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()


def test_ui_server_rejects_empty_pdf_payload(tmp_path: Path) -> None:
    server = create_ui_server(host="127.0.0.1", port=0, output_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        payload = json.dumps({"pdf_name": "empty.pdf", "pdf_base64": ""}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/benchmark",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_ui_server_preset_and_multi_pdf_and_source_filtering(tmp_path: Path) -> None:
    server = create_ui_server(host="127.0.0.1", port=0, output_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. GET /api/corpus/preset returns curated dataset breakdown
        preset_url = f"http://127.0.0.1:{port}/api/corpus/preset"
        with urllib.request.urlopen(preset_url, timeout=5) as resp:
            assert resp.status == 200
            preset = json.loads(resp.read().decode("utf-8"))
            assert preset["total_items"] >= 10
            assert "QASPER" in preset["source_counts"]
            assert "SciTLDR" in preset["source_counts"]
            assert "SciFact" in preset["source_counts"]

        # 2. POST /api/benchmark with include_preset + manual_pdfs + source_filter="all"
        manual_pdf = (
            b"Vaswani et al. (2017) introduced the Transformer architecture.\f"
            b"Lewis et al. (2020) proposed retrieval-augmented generation."
        )
        payload = json.dumps(
            {
                "include_preset": True,
                "source_filter": "all",
                "manual_pdfs": [
                    {
                        "pdf_name": "custom_paper.pdf",
                        "pdf_base64": base64.b64encode(manual_pdf).decode("ascii"),
                    }
                ],
                "query": "Summarize the key findings.",
                "mode": "simulation",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/benchmark",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert "QASPER" in data["statistical_tests_by_source"]
            assert "SciTLDR" in data["statistical_tests_by_source"]
            assert "SciFact" in data["statistical_tests_by_source"]
            assert "Manual" in data["statistical_tests_by_source"]
            assert len(data["trials"]) > 4

        # 3. POST /api/benchmark filtered to only QASPER
        qasper_payload = json.dumps(
            {
                "include_preset": True,
                "source_filter": "QASPER",
                "manual_pdfs": [],
                "mode": "simulation",
            }
        ).encode("utf-8")
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/benchmark",
            data=qasper_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=120) as resp:
            assert resp.status == 200
            q_data = json.loads(resp.read().decode("utf-8"))
            assert list(q_data["statistical_tests_by_source"].keys()) == ["QASPER"]
            assert all(t["source"] == "QASPER" for t in q_data["trials"])
    finally:
        server.shutdown()
        server.server_close()


def test_cli_ui_flag_invokes_ui_launcher(
    tmp_path: Path,
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    import vrag.cli

    called: dict[str, object] = {}

    def fake_launch_ui(
        host: str = "127.0.0.1",
        port: int = 8000,
        output_dir: Path | str = "outputs/ui",
        open_browser: bool = True,
    ) -> int:
        called["host"] = host
        called["port"] = port
        called["output_dir"] = str(output_dir)
        called["open_browser"] = open_browser
        return 0

    monkeypatch.setattr(vrag.cli, "launch_ui", fake_launch_ui)
    exit_code = main(["--ui", "--port", "8123", "--output-dir", str(tmp_path)])
    assert exit_code == 0
    assert called["host"] == "127.0.0.1"
    assert called["port"] == 8123
    assert called["output_dir"] == str(tmp_path)


def test_ui_server_returns_json_error_on_timeout_and_runtime_exception(
    tmp_path: Path,
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    import httpx

    import vrag.ui

    class FakeEvaluator:
        def __enter__(self) -> FakeEvaluator:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run_sequential_model_sweep(self, **kwargs: object) -> list[object]:
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(vrag.ui, "_build_simulation_evaluator", lambda: FakeEvaluator())

    server = create_ui_server(host="127.0.0.1", port=0, output_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        manual_pdf = b"Vaswani et al. (2017) introduced the Transformer architecture."
        payload = json.dumps(
            {
                "include_preset": False,
                "source_filter": "Manual",
                "manual_pdfs": [
                    {
                        "pdf_name": "paper.pdf",
                        "pdf_base64": base64.b64encode(manual_pdf).decode("ascii"),
                    }
                ],
                "mode": "simulation",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/benchmark",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 504
        body = json.loads(exc_info.value.read().decode("utf-8"))
        assert "timed out" in body["error"].lower()
    finally:
        server.shutdown()
        server.server_close()


def test_ui_server_async_benchmark_start_and_status_polling(tmp_path: Path) -> None:
    import time

    server = create_ui_server(host="127.0.0.1", port=0, output_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        manual_pdf = (
            b"Vaswani et al. (2017) introduced the Transformer architecture.\f"
            b"Lewis et al. (2020) proposed retrieval-augmented generation."
        )
        payload = json.dumps(
            {
                "include_preset": False,
                "source_filter": "Manual",
                "manual_pdfs": [
                    {
                        "pdf_name": "paper.pdf",
                        "pdf_base64": base64.b64encode(manual_pdf).decode("ascii"),
                    }
                ],
                "mode": "simulation",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/benchmark/start",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 202
            start_data = json.loads(resp.read().decode("utf-8"))
            job_id = start_data["job_id"]

        status_data: dict[str, object] = {}
        for _ in range(100):
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/benchmark/status?job_id={job_id}",
                timeout=5,
            ) as status_resp:
                assert status_resp.status == 200
                status_data = json.loads(status_resp.read().decode("utf-8"))
                if status_data.get("status") in ("done", "error"):
                    break
            time.sleep(0.1)

        assert status_data.get("status") == "done"
        result = status_data["result"]
        assert isinstance(result, dict)
        assert len(result["trials"]) == 6
    finally:
        server.shutdown()
        server.server_close()
