"""Static checks that the Docker packaging keeps LAW 2 (offline) and LAW 4 (one model)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (ROOT / "Dockerfile").read_text()
COMPOSE = (ROOT / "docker-compose.yml").read_text()
ENTRYPOINT = (ROOT / "docker" / "entrypoint.sh").read_text()


def test_hugging_face_is_forced_offline_at_runtime() -> None:
    assert "HF_HUB_OFFLINE=1" in DOCKERFILE
    assert "TRANSFORMERS_OFFLINE=1" in DOCKERFILE


def test_weights_are_baked_into_the_image_before_going_offline() -> None:
    download = DOCKERFILE.index("docker/download_models.py")
    offline = DOCKERFILE.index("HF_HUB_OFFLINE=1")
    assert download < offline


def test_ui_port_is_published_on_host_loopback_only() -> None:
    ports = re.findall(r'-\s*"([^"]+:\d+:\d+)"', COMPOSE)
    assert ports, "docker-compose.yml must publish the UI port"
    assert all(p.startswith("127.0.0.1:") for p in ports)


def test_ollama_api_is_not_published_to_the_host() -> None:
    assert "11434:" not in COMPOSE


def test_ollama_runs_inside_the_vrag_container_on_loopback() -> None:
    assert "OLLAMA_HOST=127.0.0.1:11434" in ENTRYPOINT
    assert "ollama serve" in ENTRYPOINT


def test_entrypoint_pulls_exactly_the_approved_models() -> None:
    assert "APPROVED_MODELS" in ENTRYPOINT


def test_shell_scripts_keep_lf_line_endings_on_windows_checkouts() -> None:
    attributes = (ROOT / ".gitattributes").read_text()
    assert re.search(r"^\*\.sh\s+text\s+eol=lf", attributes, re.M)


def test_container_allows_slow_cpu_generation() -> None:
    assert "VRAG_OLLAMA_TIMEOUT=1800" in DOCKERFILE
