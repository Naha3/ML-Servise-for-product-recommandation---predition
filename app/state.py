"""In-memory model registry: trains both models from the live database (in a background
thread, so the API is up immediately) and keeps their status/metrics for /status."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone

import pandas as pd

from app import backend_client
from app.data_utils import complete_as_of
from app.evaluation import evaluate, tune_weights
from app.forecaster import ForecastModel
from app.forecaster import train as train_forecaster
from app.recommender import HybridRecommender

log = logging.getLogger("ml.state")


class ModelState:
    def __init__(self) -> None:
        self.recommender: HybridRecommender | None = None
        self.forecaster: ForecastModel | None = None
        self.status: dict = {
            "training": False,
            "last_error": None,
            "recommender": None,
            "forecaster": None,
        }
        self._lock = threading.Lock()

    # ── training ───────────────────────────────────────────────────────────
    def train_all(self) -> None:
        """Rebuild both models. Safe to call from several places: one run at a time."""
        if not self._lock.acquire(blocking=False):
            return
        try:
            self.status.update(training=True, last_error=None)
            self._train_recommender()
            self._train_forecaster()
        except Exception as exc:  # noqa: BLE001 - surfaced through /status, service keeps running
            log.exception("training failed")
            self.status["last_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            self.status["training"] = False
            self._lock.release()

    def start_background_training(self) -> bool:
        if self.status["training"]:
            return False
        threading.Thread(target=self.train_all, name="ml-train", daemon=True).start()
        return True

    def _train_recommender(self) -> None:
        inter = backend_client.fetch_interactions()
        if inter.empty:
            raise ValueError("The database has no purchases yet.")
        inter["ts"] = pd.to_datetime(inter["ts"], utc=True).dt.tz_localize(None)
        daily = inter.groupby(inter["ts"].dt.normalize())["weight"].sum()
        as_of = complete_as_of(daily)

        # Pick the blend on a validation window BEFORE the 60-day test window, so the
        # reported test numbers are never used for tuning.
        history = inter[inter["ts"] <= as_of]
        weights, val_ndcg = tune_weights(history, k=10, test_days=60)
        model = HybridRecommender(weights=weights or None).fit(inter, as_of=as_of)
        report = evaluate(history, k=10, test_days=60, as_of=as_of, weights=model.weights)
        self.recommender = model
        self.status["recommender"] = {
            "algorithm": "Hybrid: item-item CF + category affinity + recent popularity",
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "interactions": int(len(inter)),
            "users": len(model.users),
            "items": len(model.items),
            "data_as_of": as_of.date().isoformat(),
            "weights": model.weights,
            "validation_ndcg@10": round(val_ndcg, 4),
            "evaluation": {
                "split": "temporal, last 60 days held out",
                "k": 10,
                "models": report,
            },
        }

    def _train_forecaster(self) -> None:
        sales = backend_client.fetch_sales_daily()
        if sales.empty:
            raise ValueError("The database has no sales yet.")
        model = train_forecaster(sales)
        self.forecaster = model
        self.status["forecaster"] = {
            "algorithm": "LightGBM global model, direct 30-day horizon, Tweedie + quantile bands",
            **model.metrics,
        }
