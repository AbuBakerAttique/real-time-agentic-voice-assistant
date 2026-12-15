"""Shared by the benchmark scripts: percentiles, environment details, saving results."""

import json
import platform
import subprocess
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).parent / "results"


def summarise(values: list[float], digits: int = 1) -> dict:
    """p50 is the typical case; p95 is the slow case that users notice."""
    return {
        "n": len(values),
        "p50": round(float(np.percentile(values, 50)), digits),
        "p95": round(float(np.percentile(values, 95)), digits),
        "max": round(max(values), digits),
    }


def _run(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def environment() -> dict:
    """What a reader needs to judge or repeat the numbers. Nothing that identifies the user."""
    return {
        "date": datetime.now().isoformat(timespec="minutes"),
        "commit": _run("git", "rev-parse", "--short", "HEAD"),
        "uncommitted_changes": bool(_run("git", "status", "--porcelain")),
        "chip": _run("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory_gb": round(int(_run("sysctl", "-n", "hw.memsize") or 0) / 2**30),
        "macos": platform.mac_ver()[0],
        "power": "battery" if "Battery Power" in _run("pmset", "-g", "batt") else "mains",
        "packages": {p: version(p) for p in ("mlx", "mlx-lm", "mlx-audio", "mlx-whisper")},
    }


def save(name: str, result: dict) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps({"environment": environment(), **result}, indent=1) + "\n")
    return path
