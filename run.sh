#!/usr/bin/env bash
# run.sh — Single-command entrypoint for the vrag comparative benchmarking system.
# Runs the offline demo by default, or forwards CLI flags to vrag.cli.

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

Run the vrag Verification-Driven RAG benchmarking system with a single command.

Default (no arguments):
  Runs the offline deterministic 2-model benchmark demo (outputs/demo).

Runner Options:
  -h, --help       Show this help message and exit.
  --dry-run        Print the resolved command without executing it.

CLI Mode (passes arguments directly to vrag.cli):
  --demo           Run offline deterministic 2-model benchmark sweep.
  --pdf <path>     Benchmark any academic PDF file.
  --pdf-dir <dir>  Benchmark all academic PDF files in a directory (e.g. pdfs).
  --corpus <dir>   Run curated benchmark corpus (e.g. data/benchmark_corpus).
  --doctor         Diagnose local Ollama daemon and approved 8B models.
  --ui             Launch the 100% local web UI (http://127.0.0.1:8000).
  --port <n>       Port for --ui (default: 8000).
  --output-dir <d> Output directory for telemetry.csv and summary.json.
EOF
}

DRY_RUN=false
PASSTHROUGH_ARGS=()

for arg in "$@"; do
    case "$arg" in
        -h|--help)
            print_usage
            exit 0
            ;;
        --dry-run)
            DRY_RUN=true
            ;;
        *)
            PASSTHROUGH_ARGS+=("$arg")
            ;;
    esac
done

if [[ ${#PASSTHROUGH_ARGS[@]} -eq 0 ]]; then
    CMD=("$PYTHON_BIN" -m vrag.cli --demo --output-dir outputs/demo)
else
    CMD=("$PYTHON_BIN" -m vrag.cli "${PASSTHROUGH_ARGS[@]}")
fi

if [[ "$DRY_RUN" == true ]]; then
    printf '%s ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

exec "${CMD[@]}"
