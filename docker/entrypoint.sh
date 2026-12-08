#!/usr/bin/env bash
# Starts a private Ollama on loopback, makes sure both approved models are present,
# then runs the vrag web UI (default) or any vrag CLI arguments given.
set -euo pipefail

export OLLAMA_HOST=127.0.0.1:11434
ollama serve >/tmp/ollama.log 2>&1 &

for _ in $(seq 1 60); do
    ollama list >/dev/null 2>&1 && break
    sleep 1
done
ollama list >/dev/null 2>&1 || { echo "Ollama failed to start:"; cat /tmp/ollama.log; exit 1; }

MODELS=$(python -c "from vrag.models import APPROVED_MODELS; print(' '.join(APPROVED_MODELS))")
for model in $MODELS; do
    if ! ollama show "$model" >/dev/null 2>&1; then
        echo "Downloading $model (first run only, needs internet)..."
        ollama pull "$model"
    fi
done

if [[ $# -eq 0 || "$1" == "ui" ]]; then
    # The UI binds to 127.0.0.1 inside the container (LAW 2); socat bridges the
    # container port, which compose publishes on the host's 127.0.0.1 only.
    socat TCP-LISTEN:8000,fork,reuseaddr TCP:127.0.0.1:8765 &
    echo "============================================================"
    echo " vrag is ready. Open http://localhost:8000 in your browser."
    echo " Press Ctrl+C here to stop."
    echo "============================================================"
    exec python -m vrag.cli --ui --port 8765
fi

exec python -m vrag.cli "$@"
