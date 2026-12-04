"""Unit tests for the single-command ./run.sh entrypoint."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

# run.sh is a bash script; Windows lab machines use `python -m vrag.cli` (see README).
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="run.sh requires bash")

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


def test_run_script_dry_run_defaults_to_demo_cli() -> None:
    proc = subprocess.run(
        [str(RUN_SCRIPT), "--dry-run"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "-m vrag.cli --demo --output-dir outputs/demo" in proc.stdout


def test_run_script_cli_dry_run_forwards_flags() -> None:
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
