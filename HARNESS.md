# HARNESS.md — Verification Pipeline & Execution Guide

> **Single Entrypoint**: `./verify.sh`
>
> All code changes must pass `./verify.sh` with exit code `0` before a task is considered complete.

---

## 1. Environment & Toolchain Strategy

To guarantee reproducible isolated execution without polluting system packages, `./verify.sh` uses a local virtual environment (`.venv`) managed via `uv` (if installed) or standard `python3 -m venv` fallback, with `PYTHONPATH=src`.

### Verification Stages in `./verify.sh`

| Stage | Command | Purpose |
| :--- | :--- | :--- |
| **1. Environment Bootstrap** | `.venv` activation / check | Ensures `pytest` and `ruff` are available in `.venv` or user `PATH`. |
| **2. Static Analysis (Ruff)** | `ruff check src/ tests/` | Catches unused imports, undefined names, bugbear issues, and style violations. |
| **3. Format Check (Ruff)** | `ruff format --check src/ tests/` | Ensures consistent code formatting across all modules. |
| **4. Domain Law Suite** | `pytest tests/laws/ -v -m law` | Verifies all 5 non-negotiable thesis invariants in `LAWS.md`. |
| **5. Unit Test Suite** | `pytest tests/unit/ -v` | Tests individual components (`chunker`, `retriever`, `generator`, `verifier`, `evaluator`, `corpus`, `cli`). |

---

## 2. Running the Verification Harness

```bash
./verify.sh
```

### Installing Runtime Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

### Offline Execution & Modes

The entire system is designed for **100% offline execution** (LAW 2):
- **Environment Doctor (`--doctor`)**: Verifies loopback compliance (LAW 2), daemon reachability at `http://localhost:11434`, and reports missing vs installed 8B models (`llama3.1:8b-instruct-q4_K_M`, `qwen3:8b`).
- **Deterministic Simulation Mode (`--simulation` / `--demo`)**: Runs completely without internet or model downloads, using deterministic hash-projected bag-of-words embeddings, calibrated 2-model claim generation grounded on the uploaded PDF's sentences, and an automatic PDF-grounded claim oracle.
- **Automatic Fallback on Connection Refusal**: If local Ollama is offline when running `--pdf` or `--corpus`, execution automatically falls back to Offline Simulation Mode with a diagnostic notice.
- **Live Ollama + Local HF Mode**: Once `llama3.1:8b-instruct-q4_K_M` and `qwen3:8b` are pulled in Ollama and HuggingFace weights (`BAAI/bge-small-en-v1.5`, `cross-encoder/nli-deberta-v3-small`, `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`) are cached locally, execution runs 100% offline.

---

## 3. Module Architecture Map

| Module | Primary Responsibility | Enforced Laws |
| :--- | :--- | :--- |
| `src/vrag/models.py` | Immutable dataclasses, 2 approved 8B models, Table 2 Condition A/B prompts, telemetry contracts | LAW 1, LAW 3, LAW 5 |
| `src/vrag/chunker.py` | Layout-aware PyMuPDF extraction, `tiktoken` fixed-window (`512`, overlap `64`), `BAAI/bge-small-en-v1.5` 15th-percentile semantic chunking (`max 512` tokens) | LAW 3 |
| `src/vrag/retriever.py` | Local FAISS `IndexFlatIP` cosine retrieval (`top_k=5`) with `[Chunk_ID]` & page metadata | LAW 2, LAW 3 |
| `src/vrag/generator.py` | Offline Ollama HTTP client (`http://localhost:11434`), `temperature=0.0`, `num_ctx=4096`, `num_predict=300`, `enable_thinking=False`, sequential `keep_alive=0` unload | LAW 2, LAW 3, LAW 4 |
| `src/vrag/verifier.py` | `spaCy` (`en_core_web_sm`) + regex claim/citation decomposition, `(Author, Year)` & `[Chunk_ID]` gate, `cross-encoder/nli-deberta-v3-small` pruning gate, independent `DeBERTa-v3-large` evaluation grader | LAW 1, LAW 2 |
| `src/vrag/evaluator.py` | Paired Condition A vs B1 (pre-pruning) vs B2 (post-pruning) runner, stage timers, FActScore, ConfusionMatrix, Citation P/R, RAM/VRAM telemetry, `ttest_rel` & `wilcoxon` | LAW 3, LAW 4, LAW 5 |
| `src/vrag/corpus.py` | Thesis Writing 1 stratified PDF corpus (20 QASPER, 15 SciTLDR, 15 SciFact) & deterministic ground-truth claim oracle | LAW 1, LAW 3, LAW 5 |
| `src/vrag/cli.py` | CLI entrypoint (`--pdf`, `--corpus`, `--demo`, `--doctor`) for 2-model comparison, A vs B1 vs B2 ablation tables & Appendix D CSV/JSON export | LAW 5 |
