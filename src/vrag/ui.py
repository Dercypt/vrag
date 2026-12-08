"""Zero-dependency 100% local web UI for the vrag comparative benchmarking harness."""

from __future__ import annotations

import base64
import binascii
import inspect
import json
import threading
import time
import uuid
import webbrowser
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlsplit

import httpx

from vrag.chunker import extract_pdf_pages
from vrag.corpus import build_corpus_item_oracle, load_benchmark_corpus
from vrag.evaluator import (
    ComparativeEvaluator,
    _build_pdf_claim_oracle,
    _build_simulation_evaluator,
    baseline_verified_pairs,
    compute_suite_statistics,
    export_summary_json,
    export_telemetry_csv,
)
from vrag.generator import OllamaGenerator, diagnose_ollama
from vrag.models import (
    APPROVED_MODELS,
    NUM_CTX,
    NUM_PREDICT,
    STANDARDIZED_SUMMARIZATION_PROMPT,
    PipelineMode,
    TrialTelemetry,
)
from vrag.verifier import GroundTruthFn

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_TOP_K = 5  # Table 4 retrieval budget (LAW 3).
_UPLOADED = "Uploaded"
_MODEL_LABELS = {  # Model names as written in the manuscript.
    "llama3.1:8b-instruct-q4_K_M": "Llama-3.1-8B-Instruct",
    "qwen3:8b": "Qwen3-8B",
}
# TrialTelemetry properties the page shows, computed here so the page never re-derives them.
_TRIAL_METRICS = (
    "factual_precision_pct",
    "entailment_consistency_pct",
    "citation_accuracy_pct",
    "citation_precision_pct",
    "citation_recall_pct",
    "intrinsic_hallucination_rate_pct",
    "extrinsic_hallucination_rate_pct",
    "computational_latency_sec",
)

# Optional[...] because this alias is evaluated at runtime on Python 3.9.
SweepDocument = tuple[str, bytes, str, Optional[GroundTruthFn]]


def _validate_loopback_host(host: str) -> str:
    """Enforce LAW 2: UI server must bind exclusively to a loopback address."""
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"UI server must bind to a loopback host (127.0.0.1/localhost/::1), got {host!r}."
        )
    return host


def _default_of(func: Any, name: str) -> Any:
    """Read a parameter default so the page states the settings the code actually uses."""
    return inspect.signature(func).parameters[name].default


def _page_config() -> dict[str, Any]:
    """Values the page needs from the code: model names and the fixed Table 3-4 settings."""
    temperature = _default_of(OllamaGenerator, "temperature")
    threshold = _default_of(ComparativeEvaluator, "entailment_threshold")
    return {
        "models": [{"tag": tag, "label": _MODEL_LABELS.get(tag, tag)} for tag in APPROVED_MODELS],
        "nli_threshold": threshold,
        "fixed_settings": (
            f"Fixed per Tables 3–4: uniform summary prompt · temperature {temperature:g} · "
            f"{NUM_CTX:,}-token context · {NUM_PREDICT}-token output · top-k {_TOP_K} · "
            f"NLI gate ≥ {threshold:.2f}"
        ),
    }


def _render_html_page() -> str:
    """Return the self-contained offline page (no external CDNs) with its config inlined."""
    template = resources.files("vrag").joinpath("ui.html").read_text(encoding="utf-8")
    return template.replace("__VRAG_CONFIG__", json.dumps(_page_config()))


class _BenchmarkUIState:
    """Thread-safe shared state for sequential benchmark execution and artifact export."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.lock = threading.Lock()
        self.jobs_lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self._corpus_cache: list[Any] | None = None
        self.csv_path = output_dir / "telemetry.csv"
        self.json_path = output_dir / "summary.json"

    def get_corpus(self) -> list[Any]:
        """Return cached curated corpus items so repeated UI requests avoid re-reading 50 PDFs."""
        if self._corpus_cache is None:
            self._corpus_cache = load_benchmark_corpus()
        return self._corpus_cache


class _SweepProgress:
    """Trials finished so far and the projected time left, for the status endpoint.

    Time left is projected from whole document-and-model groups (A, B1, B2), never from single
    trials: Condition A takes minutes on a CPU while B2 gates B1's draft in seconds.
    """

    def __init__(self, trial_count: int, clock: Callable[[], float] = time.perf_counter) -> None:
        self.trial_count = trial_count
        self._clock = clock
        self._started_at = clock()
        self._trials_done = 0
        self._seconds_per_group: float | None = None
        self._lock = threading.Lock()

    def advance(self) -> None:
        """Count one finished trial; each finished group refines the time projection."""
        with self._lock:
            self._trials_done += 1
            groups_done, remainder = divmod(self._trials_done, len(PipelineMode))
            if remainder == 0:
                self._seconds_per_group = (self._clock() - self._started_at) / groups_done

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            elapsed = self._clock() - self._started_at
            eta: float | None = None
            if self._seconds_per_group is not None:
                groups_total = self.trial_count / len(PipelineMode)
                eta = max(0.0, self._seconds_per_group * groups_total - elapsed)
            return {
                "trials_done": self._trials_done,
                "trial_count": self.trial_count,
                "elapsed_seconds": elapsed,
                "eta_seconds": eta,
            }


def _resolve_ui_simulation_mode(requested_mode: str) -> tuple[bool, str | None]:
    """Return (simulate, error). Live runs are never swapped for simulation silently."""
    if requested_mode == "simulation":
        return True, None
    if requested_mode != "live":
        return False, f"Unknown mode {requested_mode!r}: choose 'live' or 'simulation'."
    health = diagnose_ollama()
    if health.is_online and not health.missing_approved_models:
        return False, None
    return False, health.message


def _decode_uploads(body: dict[str, Any]) -> list[tuple[str, bytes]]:
    """Decode the `uploads` list of {name, pdf_base64} entries."""
    raw = body.get("uploads") or []
    if not isinstance(raw, list):
        raise ValueError("uploads must be a list of {name, pdf_base64} objects.")
    decoded: list[tuple[str, bytes]] = []
    for idx, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Upload #{idx} must be a {{name, pdf_base64}} object.")
        name = str(entry.get("name") or f"upload_{idx}.pdf")
        pdf_b64 = str(entry.get("pdf_base64") or "").strip()
        try:
            pdf_bytes = base64.b64decode(pdf_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"{name} is not valid base64: {exc}") from exc
        if not pdf_bytes:
            raise ValueError(f"{name} is empty.")
        decoded.append((name, pdf_bytes))
    return decoded


def _prepare_benchmark_inputs(
    body: dict[str, Any],
    state: _BenchmarkUIState,
) -> tuple[list[SweepDocument], dict[str, str], bool]:
    """Validate the request and build sweep documents, their datasets, and the run mode.

    Every document uses the Table 3 uniform prompt (LAW 3); any client `query` is ignored.
    """
    uploads = _decode_uploads(body)
    corpus = str(body.get("corpus") or "none")
    sim_mode, err_msg = _resolve_ui_simulation_mode(str(body.get("mode") or "live"))
    if err_msg is not None:
        raise ValueError(err_msg)

    sweep_docs: list[SweepDocument] = []
    source_by_doc_id: dict[str, str] = {}

    if corpus != "none":
        items = state.get_corpus()
        sources = sorted({item.benchmark_source for item in items})
        if corpus != "all" and corpus not in sources:
            raise ValueError(f"Unknown corpus {corpus!r}: choose none, all, or one of {sources}.")
        for item in items:
            if corpus in ("all", item.benchmark_source):
                # The lexical oracle only grades the simulator; live runs use the grader.
                oracle = build_corpus_item_oracle(item) if sim_mode else None
                sweep_docs.append((item.item_id, item.pdf_bytes, item.query, oracle))
                source_by_doc_id[item.item_id] = item.benchmark_source

    for idx, (name, pdf_bytes) in enumerate(uploads, start=1):
        stem = Path(name).stem or f"upload_{idx}"
        doc_id = stem if stem not in source_by_doc_id else f"{stem}_{idx}"
        oracle = _build_pdf_claim_oracle(extract_pdf_pages(pdf_bytes)) if sim_mode else None
        sweep_docs.append((doc_id, pdf_bytes, STANDARDIZED_SUMMARIZATION_PROMPT, oracle))
        source_by_doc_id[doc_id] = _UPLOADED

    if not sweep_docs:
        raise ValueError("Choose corpus PDFs or upload at least one PDF.")
    return sweep_docs, source_by_doc_id, sim_mode


def _document_of(trial: TrialTelemetry) -> str:
    """Recover the document id from `<doc_id>_<model_short>` trial ids."""
    return trial.trial_id.rsplit("_", 1)[0]


def _trial_payload(trial: TrialTelemetry, source_by_doc_id: dict[str, str]) -> dict[str, Any]:
    payload = asdict(trial)
    payload["document"] = _document_of(trial)
    payload["source"] = source_by_doc_id.get(payload["document"], _UPLOADED)
    payload["metrics"] = {name: getattr(trial, name) for name in _TRIAL_METRICS}
    for audit, claim in zip(payload["claim_audit"], trial.claim_audit):
        audit["hallucination"] = claim.hallucination_type
    return payload


def _scoped_statistics(
    pairs: list[tuple[TrialTelemetry, TrialTelemetry]],
    source_by_doc_id: dict[str, str],
) -> dict[str, list[dict[str, Any]]]:
    """Paired A-vs-B2 tests for every `<model|all>|<dataset|all>` scope with >= 2 pairs."""
    scoped: dict[str, list[tuple[TrialTelemetry, TrialTelemetry]]] = {}
    for pair in pairs:
        source = source_by_doc_id.get(_document_of(pair[0]), _UPLOADED)
        for model in ("all", pair[0].model_name):
            for dataset in ("all", source):
                scoped.setdefault(f"{model}|{dataset}", []).append(pair)
    return {
        key: [asdict(s) for s in compute_suite_statistics(scope_pairs)]
        for key, scope_pairs in scoped.items()
        if len(scope_pairs) >= 2
    }


def _execute_benchmark_sweep(
    state: _BenchmarkUIState,
    sweep_docs: list[SweepDocument],
    source_by_doc_id: dict[str, str],
    sim_mode: bool,
    progress: _SweepProgress | None = None,
) -> dict[str, Any]:
    """Run the sequential 2-model A/B1/B2 sweep under the LAW 4 lock and build the response."""
    with state.lock:
        evaluator = _build_simulation_evaluator() if sim_mode else ComparativeEvaluator()
        if progress is not None:
            evaluator.on_trial = lambda _trial: progress.advance()
        with evaluator:
            groups = evaluator.run_sequential_model_sweep(
                documents=sweep_docs,
                models=APPROVED_MODELS,
                top_k=_TOP_K,
            )
        pairs = baseline_verified_pairs(groups)
        stats = compute_suite_statistics(pairs)
        all_trials = [t for group in groups for t in group]
        export_telemetry_csv(all_trials, state.csv_path)
        export_summary_json(all_trials, stats, state.json_path)

    return {
        "simulation_mode": sim_mode,
        "trials": [_trial_payload(t, source_by_doc_id) for t in all_trials],
        "statistical_tests": [asdict(s) for s in stats],
        "statistical_tests_by_scope": _scoped_statistics(pairs, source_by_doc_id),
    }


def create_ui_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    output_dir: Path | str = "outputs/ui",
) -> ThreadingHTTPServer:
    """Create a local-only HTTP server serving the vrag benchmark UI."""
    validated_host = _validate_loopback_host(host)
    state = _BenchmarkUIState(output_dir=Path(output_dir))
    html_bytes = _render_html_page().encode("utf-8")

    class VragUIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str, download_name: str) -> None:
            if not path.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "No benchmark output yet."})
                return
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if self.path == "/api/health":
                health = diagnose_ollama()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ready": health.is_online and not health.missing_approved_models,
                        "is_online": health.is_online,
                        "missing_approved_models": list(health.missing_approved_models),
                        "message": health.message,
                    },
                )
                return

            if self.path == "/api/corpus/preset":
                try:
                    items = state.get_corpus()
                except (FileNotFoundError, ValueError) as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                counts = dict(Counter(item.benchmark_source for item in items))
                self._send_json(HTTPStatus.OK, {"total_items": len(items), "source_counts": counts})
                return

            parsed = urlsplit(self.path)
            if parsed.path == "/api/benchmark/status":
                job_id = (parse_qs(parsed.query).get("job_id") or [""])[0]
                with state.jobs_lock:
                    job = state.jobs.get(job_id)
                    if job is None:
                        self._send_json(
                            HTTPStatus.NOT_FOUND,
                            {"error": f"Unknown benchmark job: {job_id}"},
                        )
                        return
                    snapshot = {k: v for k, v in job.items() if k != "progress"}
                    progress = job["progress"]
                snapshot.update(progress.snapshot())
                self._send_json(HTTPStatus.OK, snapshot)
                return

            if self.path == "/api/export/csv":
                self._send_file(state.csv_path, "text/csv; charset=utf-8", "telemetry.csv")
                return

            if self.path == "/api/export/json":
                self._send_file(state.json_path, "application/json; charset=utf-8", "summary.json")
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path not in ("/api/benchmark", "/api/benchmark/start"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_len)
                body = json.loads(raw_body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
                return

            try:
                sweep_docs, source_by_doc_id, sim_mode = _prepare_benchmark_inputs(body, state)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if self.path == "/api/benchmark/start":
                job_id = uuid.uuid4().hex
                trial_count = len(sweep_docs) * len(APPROVED_MODELS) * len(PipelineMode)
                progress = _SweepProgress(trial_count)
                with state.jobs_lock:
                    state.jobs[job_id] = {
                        "job_id": job_id,
                        "status": "running",
                        "progress": progress,
                    }

                def _run_job() -> None:
                    try:
                        result = _execute_benchmark_sweep(
                            state, sweep_docs, source_by_doc_id, sim_mode, progress
                        )
                        with state.jobs_lock:
                            state.jobs[job_id]["status"] = "done"
                            state.jobs[job_id]["result"] = result
                    except Exception as exc:
                        with state.jobs_lock:
                            state.jobs[job_id]["status"] = "error"
                            state.jobs[job_id]["error"] = str(exc)

                threading.Thread(target=_run_job, daemon=True).start()
                self._send_json(
                    HTTPStatus.ACCEPTED,
                    {
                        "job_id": job_id,
                        "status": "running",
                        "doc_count": len(sweep_docs),
                        "trial_count": trial_count,
                    },
                )
                return

            # LAW 4: Serialize benchmark execution so at most one 8B model is loaded at a time.
            try:
                result = _execute_benchmark_sweep(state, sweep_docs, source_by_doc_id, sim_mode)
            except httpx.TimeoutException as exc:
                self._send_json(
                    HTTPStatus.GATEWAY_TIMEOUT,
                    {"error": f"Ollama request timed out: {exc}"},
                )
                return
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Benchmark execution failed: {exc}"},
                )
                return

            self._send_json(HTTPStatus.OK, result)

    return ThreadingHTTPServer((validated_host, port), VragUIHandler)


def launch_ui(
    host: str = "127.0.0.1",
    port: int = 8000,
    output_dir: Path | str = "outputs/ui",
    open_browser: bool = True,
) -> int:
    """Start the local web UI server and block until interrupted."""
    server = create_ui_server(host=host, port=port, output_dir=output_dir)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"vrag UI running at {url} (Press Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down vrag UI...")
    finally:
        server.shutdown()
        server.server_close()
    return 0
