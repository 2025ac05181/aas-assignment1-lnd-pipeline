"""Runs the full flow once per test session: reset -> synthetic data -> batch DAG -> human approvals -> event DAG."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _run(*args):
    subprocess.run([sys.executable, "run_pipeline.py", *args], cwd=ROOT, check=True, capture_output=True)


@pytest.fixture(scope="session", autouse=True)
def pipeline_state():
    _run("reset")
    _run("generate-data")
    _run("run", "--mode", "batch")
    _run("approve", "--plan", "PLN-E1001", "--actor", "M2001", "--role", "Manager")
    _run("approve", "--plan", "PLN-E1002", "--actor", "M2002", "--role", "Manager")
    _run("approve", "--plan", "PLN-E1003", "--actor", "M2004", "--role", "PoC manager")
    _run("listen")
    _run("simulate-arrival")
    _run("run", "--mode", "on-demand", "--employee", "E1005")
    yield
