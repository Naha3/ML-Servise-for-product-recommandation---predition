"""Pulls training data from core-api's internal export endpoints (CSV)."""

import io

import httpx
import pandas as pd

from app import config


def _get_csv(path: str) -> pd.DataFrame:
    resp = httpx.get(
        f"{config.BACKEND_URL}{path}",
        headers={"X-Internal-Key": config.INTERNAL_API_KEY},
        timeout=120.0,
    )
    resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text))


def fetch_interactions() -> pd.DataFrame:
    """One row per purchased order line (cancelled / refunded orders already excluded)."""
    df = _get_csv("/internal/ml/interactions")
    return df.rename(columns={"quantity": "weight"})


def fetch_sales_daily() -> pd.DataFrame:
    return _get_csv("/internal/ml/sales-daily")
