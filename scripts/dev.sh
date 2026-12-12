#!/usr/bin/env bash
# Start the ML service, API gateway and web app together; Ctrl-C stops all three.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f services/ml/artifacts/registry.json ]; then
  echo "No trained model found - running the pipeline first (about a minute)..."
  make train
fi

pids=()
cleanup() { echo; echo "stopping..."; kill "${pids[@]}" 2>/dev/null || true; wait; }
trap cleanup INT TERM EXIT

.venv/bin/uvicorn app.main:app --app-dir services/ml --port 8001 & pids+=($!)
(cd services/api && ../../.venv/bin/uvicorn app.main:app --port 8000) & pids+=($!)

for _ in $(seq 1 30); do curl -fs localhost:8001/health >/dev/null && break; sleep 1; done
if [ ! -f services/api/creditai.db ]; then (cd services/api && ../../.venv/bin/python -m app.seed); fi

npm --prefix apps/web run dev & pids+=($!)
echo
echo "  customer site   http://localhost:5173"
echo "  admin console   http://localhost:5173/admin"
echo "  API docs        http://localhost:8000/docs  |  ML docs http://localhost:8001/docs"
wait
