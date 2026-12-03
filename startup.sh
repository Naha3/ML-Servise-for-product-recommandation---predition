#!/usr/bin/env bash
# Azure App Service (Linux, Python) startup command:  bash startup.sh
set -e

# LightGBM needs the OpenMP runtime (libgomp1), which the host image may not ship.
if ! python -c "import lightgbm" >/dev/null 2>&1; then
  apt-get update && apt-get install -y --no-install-recommends libgomp1
fi

# One worker on purpose: the trained models live in this process's memory.
exec python -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
