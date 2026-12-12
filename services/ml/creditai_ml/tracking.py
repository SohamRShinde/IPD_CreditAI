"""Run tracking: stage status, timings and logs written to ``stages.json`` as the run progresses.

The admin console polls this file through the ML service to show live progress
of a retraining job.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import traceback
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

STAGES = [
    ("data", "Data loading", "Load applications, derive splits"),
    ("features", "WoE binning", "Feature engineering, monotonic WoE, IV selection"),
    ("graph", "Graph embeddings", "Applicant graph + GraphSAGE (or PCA fallback)"),
    ("training", "Model training", "Scorecard, Optuna-tuned XGBoost + LightGBM"),
    ("calibration", "Calibration", "Isotonic regression and held-out evaluation"),
    ("risk", "Risk engine", "PD -> EL, risk-based rate, EMI, policy decisions"),
    ("explain", "Explanation", "TreeSHAP contributions and reason codes"),
    ("fairness", "Fairness audit", "DIR / DPD by gender and age band"),
]


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class RunTracker:
    def __init__(self, run_dir: Path, run_id: str, meta: dict | None = None, echo: bool = True):
        self.run_dir = run_dir
        self.echo = echo
        self._current: dict | None = None
        self._t0 = time.perf_counter()
        self.state = {
            "run_id": run_id,
            "status": "running",
            "started_at": now(),
            "finished_at": None,
            "duration_s": None,
            "pid": os.getpid(),
            "meta": meta or {},
            "stages": [
                {"key": k, "name": n, "description": d, "status": "pending", "started_at": None,
                 "duration_s": None, "logs": []}
                for k, n, d in STAGES
            ],
        }
        run_dir.mkdir(parents=True, exist_ok=True)
        self._logfile = open(run_dir / "run.log", "a", buffering=1)  # noqa: SIM115
        self._write()

    def _write(self) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.run_dir, prefix=".stages-", suffix=".json")
        with os.fdopen(fd, "w") as fh:
            json.dump(self.state, fh, indent=2)
        os.replace(tmp, self.run_dir / "stages.json")

    def log(self, msg: str) -> None:
        elapsed = time.perf_counter() - self._t0
        line = f"[{elapsed:7.1f}s] {msg}"
        if self._current is not None:
            self._current["logs"].append(line)
        self._logfile.write(line + "\n")
        if self.echo:
            print(line, flush=True)
        self._write()

    @contextmanager
    def stage(self, key: str):
        s = next(x for x in self.state["stages"] if x["key"] == key)
        s["status"], s["started_at"] = "running", now()
        self._current = s
        self._write()
        t0 = time.perf_counter()
        try:
            yield s
        except Exception as exc:
            s["status"] = "failed"
            s["duration_s"] = round(time.perf_counter() - t0, 2)
            self.state["status"] = "failed"
            self.state["error"] = f"{type(exc).__name__}: {exc}"
            self.log("ERROR " + traceback.format_exc().strip().splitlines()[-1])
            self.state["finished_at"] = now()
            self._write()
            raise
        s["status"] = "done"
        s["duration_s"] = round(time.perf_counter() - t0, 2)
        self._current = None
        self._write()

    def finish(self) -> None:
        self.state["status"] = "completed"
        self.state["finished_at"] = now()
        self.state["duration_s"] = round(time.perf_counter() - self._t0, 2)
        self._write()
        self._logfile.close()
