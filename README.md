# vrag — Verification-Driven RAG Comparative Benchmarking Harness

> **Thesis**: *A Comparative Study on Reducing Hallucinations in Lightweight Open-Source Large Language Models Using a Verification-Driven RAG Pipeline*

`vrag` is a 100% offline Python benchmarking harness (CLI) built to evaluate **Condition A (Standard Naive RAG)** against **Condition B1 (Pre-Pruning Semantic Chunking + Bounded Prompt Ablation)** and **Condition B2 (Full Verification-Driven RAG with Sentence-Level NLI Gate)** across two 8B open-weight models under 4-bit `Q4_K_M` quantization:

| Model (Ollama 4-bit `Q4_K_M`) | Vendor | Parameter Tier |
| :--- | :--- | :---: |
| `llama3.1:8b-instruct-q4_K_M` | Meta | 8B |
| `qwen3:8b` | Alibaba / Qwen Team | 8B |

---

## Pipeline Specifications (Chapter 3, Table 4)

- **PDF Extraction**: `pymupdf` (`fitz`) with layout-aware multi-column block sorting and header/footer/page-number stripping.
- **Condition A Chunking**: `tiktoken` fixed-size token splitter (`512` tokens per chunk, `64`-token overlap).
- **Condition B Chunking**: `BAAI/bge-small-en-v1.5` semantic cosine-similarity grouper splitting when similarity drops below the **15th-percentile** breakpoint threshold (`max 512` tokens per chunk).
- **Retrieval**: `faiss-cpu` (`IndexFlatIP`) with normalized `BAAI/bge-small-en-v1.5` embeddings (`top_k = 5`).
- **Generation**: Local Ollama (`http://localhost:11434`), `temperature = 0.0`, `num_ctx = 4096`, `num_predict = 300`, `enable_thinking = False` (`qwen3:8b`), sequential `keep_alive = 0` unloading.
- **Claim Decomposition**: `spaCy` (`en_core_web_sm`) + regex `(Author, Year)` and `[Chunk_ID]` parser.
- **Runtime NLI Gate**: `cross-encoder/nli-deberta-v3-small` pruning Neutral/Contradiction and invalid-citation claims.
- **Independent Evaluation Grader**: `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, applied identically to Conditions A, B1 and B2 in live runs (the lexical claim oracle grades the offline simulator only).
- **Core Metrics**: Factual Precision (FActScore), NLI Entailment Consistency, Citation Precision & Recall, Computational Latency, and Paired *t*-test / Wilcoxon Signed-Rank Test ($\alpha = 0.05$).

---

## Quickstart

### 1. Run the System (One-Line Command)
```bash
# Offline deterministic 2-model demo
./run.sh --demo --output-dir outputs/demo

# Benchmark any academic PDF
./run.sh --pdf path/to/paper.pdf --output-dir outputs/run1

# Run Thesis Writing 1 stratified corpus (20 QASPER, 15 SciTLDR, 15 SciFact)
./run.sh --corpus data/benchmark_corpus --output-dir outputs/corpus

# Check local Ollama daemon & installed 8B models
./run.sh --doctor

# Local web UI on http://127.0.0.1:8000 (loopback only)
./run.sh --ui
```

The web UI runs the same A/B1/B2 sweep as the CLI on Thesis Writing 1 corpus PDFs, uploaded PDFs, or both. Every document uses the Table 3 summary prompt and the Table 4 settings, so it offers no prompt or parameter inputs. You choose Live or Simulation explicitly; Live is refused while Ollama is not ready. Results show the four paired A vs. B2 metrics with p-values, the descriptive breakdown, and a per-document view. Opening a PDF shows its Condition A summary with each hallucinated claim highlighted, the B2 draft with the claims the gate removed struck out, and the gate's claim-by-claim audit with the grader's verdict. They can be filtered by model and dataset and are downloadable as `telemetry.csv` and `summary.json`.

Live runs (`--pdf`, `--pdf-dir`, `--corpus`) need Ollama with both approved models. If either is unavailable, the CLI prints the `--doctor` diagnostics and exits with code `2`; it never switches to the simulator on its own. Add `--simulation` to run the scripted offline simulator explicitly. Its rows are labelled `simulated = true` in `telemetry.csv` and `summary.json`, and without `--output-dir` they are written to `outputs/simulation/`. Simulated numbers are a smoke test, not thesis results.

Each run exports Conditions A, B1 and B2 for every document and model; the paired statistics compare A vs. B2.

B1 and B2 send Ollama the identical request, so the model generates that draft once and B2 gates exactly the draft B1 logged: B1 → B2 isolates the NLI gate, and B2 reports the `t_generate` B1 measured. The independent grader scores every condition, but it is evaluation rather than pipeline, so B2's `t_verify` times only the runtime gate. Before a sweep loads its first model, it unloads any other approved model a cut-short run left resident, so two 8B models never share RAM.

### 2. Setup & Verify
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
./verify.sh
```

The package supports Python 3.9+ (`requires-python = ">=3.9"`); the UC CITCS lab workstations run Python 3.11+.

### 3. Windows 11 (UC CITCS Lab Workstations)
`run.sh` and `verify.sh` are bash scripts. On Windows, run the same steps from PowerShell:
```powershell
# Setup
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
$env:OMP_NUM_THREADS = "1"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

# Run (equivalent of ./run.sh)
python -m vrag.cli --doctor
python -m vrag.cli --corpus data/benchmark_corpus --output-dir outputs/corpus
python -m vrag.cli --pdf path\to\paper.pdf --output-dir outputs/run1

# Verify (equivalent of ./verify.sh; the bash run.sh tests are skipped on Windows)
ruff check src/ tests/
ruff format --check src/ tests/
python -m pytest tests/laws/ -m law
python -m pytest tests/unit/
```
