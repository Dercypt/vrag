#!/usr/bin/env bash
# run.sh — Single-command entrypoint for the vrag comparative benchmarking system.
# Launches the Streamlit dashboard by default, or forwards CLI flags to vrag.cli.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

USER_SITE="$(python3 -m site --user-site 2>/dev/null || true)"
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONPATH="${ROOT_DIR}/src:${USER_SITE}:${PYTHONPATH:-}"
export PATH="${ROOT_DIR}/.venv/bin:${HOME}/Library/Python/3.9/bin:/opt/homebrew/bin:/usr/local/bin:${PATH}"

if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
    PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

print_usage() {
    cat <<'EOF'
Usage: ./run.sh [OPTIONS]

Run the vrag Verification-Driven RAG system with a single command.

Default (no arguments):
  Launches the local Streamlit comparative dashboard (http://localhost:8501).

Runner Options:
  -h, --help       Show this help message and exit.
  --ui             Explicitly launch the local Streamlit dashboard (default).
  --dry-run        Print the resolved command without executing it.

CLI Mode (passes arguments directly to vrag.cli):
  --demo           Run offline deterministic 4-model benchmark sweep.
  --pdf <path>     Benchmark any academic PDF file.
  --corpus <dir>   Run curated benchmark corpus (e.g. data/benchmark_corpus).
  --doctor         Diagnose local Ollama daemon and approved 7B-9B models.
  --output-dir <d> Output directory for telemetry.csv and summary.json.
EOF
}

DRY_RUN=false
FORCE_UI=false
PASSTHROUGH_ARGS=()

for arg in "$@"; do
    case "$arg" in
        -h|--help)
            print_usage
            exit 0
            ;;
        --ui)
            FORCE_UI=true
            ;;
        --dry-run)
            DRY_RUN=true
            ;;
        *)
            PASSTHROUGH_ARGS+=("$arg")
            ;;
    esac
done

if [[ "$FORCE_UI" == true || ${#PASSTHROUGH_ARGS[@]} -eq 0 ]]; then
    CMD=("$PYTHON_BIN" -m streamlit run "${ROOT_DIR}/src/vrag/ui.py" --server.address 127.0.0.1)
else
    CMD=("$PYTHON_BIN" -m vrag.cli "${PASSTHROUGH_ARGS[@]}")
fi

if [[ "$DRY_RUN" == true ]]; then
    printf '%s ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

exec "${CMD[@]}"
