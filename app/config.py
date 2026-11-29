"""Settings from environment variables (optionally loaded from ml-service/.env)."""

import os
from pathlib import Path


def _load_dotenv() -> None:
    path = Path(__file__).resolve().parents[1] / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# core-api, including the /api/v1 prefix.
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000/api/v1").rstrip("/")
# Shared secret: the ML service sends it to core-api and requires it from core-api.
INTERNAL_API_KEY = os.getenv("INTERNAL_API_KEY", "devInternalKey")
# Models are rebuilt from the live database this often (hours). 0 disables the schedule.
RETRAIN_EVERY_HOURS = float(os.getenv("RETRAIN_EVERY_HOURS", "6"))
