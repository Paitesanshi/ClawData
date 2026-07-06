from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .common import iter_json_objects, mean_numeric


def _first_metric_object(stdout: str, stderr: str) -> dict[str, Any] | None:
    for text in (stdout, stderr):
        for value in iter_json_objects(text):
            if isinstance(value, dict) and mean_numeric(value) is not None:
                return value
    return None


def _last_numeric_line(stdout: str, stderr: str) -> float | None:
    number_pattern = re.compile(r"^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$")
    for text in (stdout, stderr):
        for line in reversed(text.splitlines()):
            stripped = line.strip()
            if not stripped or not number_pattern.match(stripped):
                continue
            try:
                return float(stripped)
            except ValueError:
                continue
    return None


def _parse_reward_output(stdout: str, stderr: str) -> tuple[float | None, dict[str, Any] | None]:
    metrics = _first_metric_object(stdout, stderr)
    if metrics is not None:
        return mean_numeric(metrics), metrics
    scalar_score = _last_numeric_line(stdout, stderr)
    if scalar_score is not None:
        return scalar_score, {"score": scalar_score}
    return None, None


def _run_reward_subprocess(script: Path, workspace: Path, timeout_sec: int) -> dict[str, Any]:
    started = time.time()
    try:
        completed = subprocess.run(
            [sys.executable, str(script), str(workspace)],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        return {
            "available": True,
            "method": "subprocess_cli",
            "score": None,
            "metrics": None,
            "timed_out": True,
            "duration_sec": time.time() - started,
            "stdout": exc.stdout if isinstance(exc.stdout, str) else "",
            "stderr": exc.stderr if isinstance(exc.stderr, str) else "",
            "error": "reward timed out",
        }

    score, metrics = _parse_reward_output(completed.stdout, completed.stderr)
    return {
        "available": True,
        "method": "subprocess_cli",
        "score": score,
        "metrics": metrics,
        "returncode": completed.returncode,
        "timed_out": timed_out,
        "duration_sec": time.time() - started,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def run_reward_script(
    workspace: Path,
    timeout_sec: int,
) -> dict[str, Any]:
    script = workspace / "reward" / "test.py"
    if not script.exists():
        return {
            "available": False,
            "method": None,
            "score": None,
            "metrics": None,
            "error": "reward/test.py not found",
        }

    return _run_reward_subprocess(script, workspace, timeout_sec)


def extract_reward_from_run_response(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        return {"available": False, "score": None, "metrics": None, "error": "response is not object"}
    hook = body.get("hook")
    if not isinstance(hook, dict):
        return {"available": False, "score": None, "metrics": None, "error": "response has no hook object"}
    stdout = hook.get("stdout") if isinstance(hook.get("stdout"), str) else ""
    stderr = hook.get("stderr") if isinstance(hook.get("stderr"), str) else ""
    score, metrics = _parse_reward_output(stdout, stderr)
    return {
        "available": True,
        "score": score,
        "metrics": metrics,
        "returncode": hook.get("returncode"),
        "stdout": stdout,
        "stderr": stderr,
        "duration_sec": hook.get("duration_sec"),
    }
