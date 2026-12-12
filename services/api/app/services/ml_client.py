"""Thin HTTP client for the internal ML service."""

from __future__ import annotations

from typing import Any

import httpx
from fastapi import HTTPException

from ..core.config import get_settings


class MLClient:
    def __init__(self, base_url: str | None = None, token: str | None = None, timeout: float | None = None,
                 transport: httpx.BaseTransport | None = None):
        s = get_settings()
        self._client = httpx.Client(base_url=base_url or s.ml_service_url, timeout=timeout or s.ml_timeout_s,
                                    headers={"X-Internal-Token": token or s.ml_internal_token}, transport=transport)

    def _call(self, method: str, path: str, **kw) -> Any:
        try:
            r = self._client.request(method, path, **kw)
        except httpx.HTTPError as e:
            raise HTTPException(503, f"ML service unavailable: {e.__class__.__name__}") from e
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise HTTPException(r.status_code if r.status_code < 500 else 502, f"ML service: {detail}")
        return r.json()

    def health(self) -> dict:
        return self._call("GET", "/health")

    def score(self, payload: dict, run_id: str | None = None) -> dict:
        return self._call("POST", "/v1/score", json=payload, params={"run_id": run_id} if run_id else None)

    def models(self) -> dict:
        return self._call("GET", "/v1/models")

    def model(self, run_id: str, sections: str | None = None) -> dict:
        return self._call("GET", f"/v1/models/{run_id}", params={"sections": sections} if sections else None)

    def model_log(self, run_id: str) -> dict:
        return self._call("GET", f"/v1/models/{run_id}/log")

    def promote(self, run_id: str, by: str) -> dict:
        return self._call("POST", f"/v1/models/{run_id}/promote", json={"by": by})

    def config(self) -> dict:
        return self._call("GET", "/v1/config")

    def start_training(self, n_trials: int, graph_method: str, by: str) -> dict:
        return self._call("POST", "/v1/jobs/train", json={"n_trials": n_trials, "graph_method": graph_method},
                          params={"requested_by": by})

    def jobs(self) -> list:
        return self._call("GET", "/v1/jobs")

    def job(self, job_id: str) -> dict:
        return self._call("GET", f"/v1/jobs/{job_id}")

    def neighbourhood(self, applicant_id: int) -> dict:
        return self._call("GET", f"/v1/graph/neighbourhood/{applicant_id}")

    def scenarios(self) -> list:
        return self._call("GET", "/v1/graph/scenarios")

    def holdout_sample(self, n: int, seed: int = 0) -> list:
        return self._call("GET", "/v1/holdout/sample", params={"n": n, "seed": seed})


_client: MLClient | None = None


def get_ml() -> MLClient:
    global _client
    if _client is None:
        _client = MLClient()
    return _client
