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
- **Independent Evaluation Grader**: `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` + oracle/human audit.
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
```

### 2. Setup & Verify
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
./verify.sh
```
