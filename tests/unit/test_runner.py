"""Unit tests for the single-command ./run.sh entrypoint."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_SCRIPT = REPO_ROOT / "run.sh"


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    return env


def test_run_script_exists_and_is_executable() -> None:
    assert RUN_SCRIPT.is_file(), f"Missing {RUN_SCRIPT}"
    assert os.access(RUN_SCRIPT, os.X_OK), f"{RUN_SCRIPT} must be executable"


def test_run_script_help_shows_usage() -> None:
    proc = subprocess.run(
        [str(RUN_SCRIPT), "--help"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "./run.sh" in proc.stdout
    assert "--demo" in proc.stdout
    assert "--doctor" in proc.stdout


def test_run_script_dry_run_defaults_to_streamlit_ui() -> None:
    proc = subprocess.run(
        [str(RUN_SCRIPT), "--dry-run"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "-m streamlit run" in proc.stdout
    assert "src/vrag/ui.py" in proc.stdout
    assert "--server.address 127.0.0.1" in proc.stdout


def test_run_script_explicit_ui_flag_and_cli_dry_run() -> None:
    ui_proc = subprocess.run(
        [str(RUN_SCRIPT), "--ui", "--dry-run"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert ui_proc.returncode == 0, ui_proc.stderr
    assert "-m streamlit run" in ui_proc.stdout
    assert "--server.address 127.0.0.1" in ui_proc.stdout

    cli_proc = subprocess.run(
        [str(RUN_SCRIPT), "--dry-run", "--doctor"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr
    assert "-m vrag.cli --doctor" in cli_proc.stdout


def test_run_script_forwards_cli_flags_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "demo_out"
    proc = subprocess.run(
        [str(RUN_SCRIPT), "--demo", "--output-dir", str(out_dir)],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (out_dir / "telemetry.csv").is_file()
    assert (out_dir / "summary.json").is_file()
