"""In-app process manager for the 1-day MQTT -> DB -> AI -> DB live pipeline."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.config.settings import APP_ROOT

_PROCS: dict[str, subprocess.Popen[bytes]] = {}


def _is_running(proc: subprocess.Popen[bytes] | None) -> bool:
    return proc is not None and proc.poll() is None


def get_pipeline_status() -> dict[str, bool]:
    """Return running status for each of the 3 live pipeline workers."""
    return {
        "subscriber": _is_running(_PROCS.get("subscriber")),
        "orchestrator": _is_running(_PROCS.get("orchestrator")),
        "publisher": _is_running(_PROCS.get("publisher")),
    }


def start_1day_live_pipeline(interval_s: float = 2.0, scenario_id: str = "sim_1d_live_001") -> dict[str, Any]:
    """Launch MQTT subscriber, AI orchestrator, and 1-day MQTT publisher."""
    log_dir = APP_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(APP_ROOT)
    py = sys.executable

    specs = {
        "subscriber": [py, "backend/mqtt_subscriber.py"],
        "orchestrator": [
            py,
            "pipeline/orchestrator.py",
            "--poll",
            "--interval",
            "10",
            "--scenario-id",
            scenario_id,
        ],
        "publisher": [
            py,
            "mqtt/publisher.py",
            "--input",
            f"scenario_generator/scenarios/{scenario_id}.jsonl.gz",
            "--interval",
            str(interval_s),
        ],
    }

    started = []
    for name, cmd in specs.items():
        if _is_running(_PROCS.get(name)):
            continue
        log_file = (log_dir / f"{name}.log").open("wb")
        proc = subprocess.Popen(
            cmd,
            cwd=str(APP_ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        _PROCS[name] = proc
        started.append(name)

    return {"started": started, "status": get_pipeline_status()}


def stop_1day_live_pipeline() -> dict[str, bool]:
    """Terminate all running live pipeline workers."""
    for name, proc in list(_PROCS.items()):
        if _is_running(proc):
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        _PROCS.pop(name, None)
    return get_pipeline_status()
