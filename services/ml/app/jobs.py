"""Background training jobs.

Training runs in a separate OS process (``python -m creditai_ml.cli train``) so
a 2-3 minute pipeline never blocks the scoring event loop. Progress is read
back from the run's ``stages.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from datetime import UTC, datetime

from creditai_ml.config import PACKAGE_ROOT, RUNS_DIR
from creditai_ml.pipeline import new_run_id


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def start(self, n_trials: int, graph_method: str, requested_by: str = "admin") -> dict:
        with self._lock:
            if any(j["proc"].poll() is None for j in self._jobs.values()):
                raise RuntimeError("a training job is already running")
            run_id = new_run_id()
            cmd = [sys.executable, "-m", "creditai_ml.cli", "train", "--run-id", run_id, "--trials", str(n_trials),
                   "--graph", graph_method, "--quiet"]
            proc = subprocess.Popen(cmd, cwd=PACKAGE_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            job = {"job_id": run_id, "run_id": run_id, "proc": proc, "n_trials": n_trials,
                   "graph_method": graph_method, "requested_by": requested_by,
                   "submitted_at": datetime.now(UTC).isoformat(timespec="seconds")}
            self._jobs[run_id] = job
            return self.view(job)

    def view(self, job: dict) -> dict:
        code = job["proc"].poll()
        stages = {}
        path = RUNS_DIR / job["run_id"] / "stages.json"
        if path.exists():
            try:
                stages = json.loads(path.read_text())
            except json.JSONDecodeError:
                stages = {}
        status = "running" if code is None else ("completed" if code == 0 else "failed")
        error = None
        if code not in (None, 0) and job["proc"].stderr:
            error = job["proc"].stderr.read().decode(errors="replace")[-2000:]
        return {k: v for k, v in job.items() if k != "proc"} | {"status": status, "exit_code": code,
                                                                "progress": stages, "error": error}

    def get(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        return self.view(job) if job else None

    def list(self) -> list[dict]:
        return [self.view(j) for j in sorted(self._jobs.values(), key=lambda j: j["submitted_at"], reverse=True)]
