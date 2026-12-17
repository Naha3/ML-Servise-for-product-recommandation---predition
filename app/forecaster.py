"""Demand forecaster (docs/10-ai-ml-roadmap.md section 5; method from platform-prediction-demo).

One global LightGBM model for every (store, product), a DIRECT 30-day-ahead strategy:

* every lag / rolling feature is at least H=30 days old, so the day-t forecast only uses
  facts that are known 30 days earlier — one model forecasts all of the next 30 days at
  once, with no recursive error build-up;
* calendar features: day-of-week, month, and the distance to Ramzan / Eid / Diwali /
  Christmas / Black Friday / 11.11 (see calendar_events.py);
* Tweedie loss (counts with zeros) for the point forecast, plus 10% / 90% quantile models
  for the uncertainty band.

`train()` also runs a time-based backtest (train up to 90 days ago, score the last 90) and
reports WAPE against two baselines — never a random split, so there is no leakage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import pandas as pd

from app.calendar_events import EVENT_NAMES, event_dates, nearest_offset
from app.data_utils import complete_as_of

H = 30
LAGS = [H, H + 7, H + 14, H + 21]
BACKTEST_DAYS = 90
Z_80 = 1.2816  # one-sided z for the 10% / 90% quantiles


# ── data ────────────────────────────────────────────────────────────────────
def build_panel(sales: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Dense daily series per (store, product) from its first sale to `as_of`
    (days without a sale are real zeros)."""
    sales = sales.assign(date=pd.to_datetime(sales["date"]))
    sales = sales[sales["date"] <= as_of]
    frames = []
    for (store, product), g in sales.groupby(["store_id", "product_id"]):
        days = pd.date_range(g["date"].min(), as_of, freq="D")
        units = g.groupby("date")["units_sold"].sum().reindex(days).fillna(0.0)
        frames.append(
            pd.DataFrame(
                {
                    "date": days,
                    "store_id": store,
                    "product_id": product,
                    "category": g["category"].iloc[0],
                    "units_sold": units.to_numpy(),
                }
            )
        )
    if not frames:
        raise ValueError("No sales history to train on.")
    return pd.concat(frames, ignore_index=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    g = df.groupby(["store_id", "product_id"])["units_sold"]
    for k in LAGS:
        df[f"units_lag_{k}"] = g.shift(k)
    shifted = g.shift(H)
    keys = [df["store_id"], df["product_id"]]
    df["roll_mean_7"] = shifted.groupby(keys).transform(lambda s: s.rolling(7, min_periods=3).mean())
    df["roll_mean_28"] = shifted.groupby(keys).transform(lambda s: s.rolling(28, min_periods=7).mean())
    df["naive_364"] = g.shift(364)
    df["dow"] = df["date"].dt.day_of_week
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["dow"] >= 5).astype(int)

    ev = event_dates()
    unique = pd.Series(df["date"].dt.normalize().unique())
    offsets = pd.DataFrame(
        {f"{name}_offset": unique.map(lambda d, n=name: nearest_offset(d.date(), ev[n])) for name in EVENT_NAMES}
    )
    offsets["date"] = unique
    return df.merge(offsets, on="date", how="left")


def feature_columns() -> list[str]:
    return [
        *[f"units_lag_{k}" for k in LAGS],
        "roll_mean_7",
        "roll_mean_28",
        "dow",
        "month",
        "is_weekend",
        "store_c",
        "product_c",
        "category_c",
        *[f"{n}_offset" for n in EVENT_NAMES],
    ]


def wape(actual, pred) -> float:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.abs(pred - actual).sum() / max(1e-9, actual.sum()))


# ── model ───────────────────────────────────────────────────────────────────
@dataclass
class ForecastModel:
    as_of: pd.Timestamp
    horizon: int
    point: lgb.LGBMRegressor
    low: lgb.LGBMRegressor
    high: lgb.LGBMRegressor
    categories: dict[str, list[str]]
    metrics: dict
    # store_id -> product_id -> {"daily": [...], "history": [...]}
    predictions: dict[str, dict[str, dict]] = field(default_factory=dict)
    trained_at: str = ""

    def for_store(self, store_id: str, days: int) -> dict | None:
        products = self.predictions.get(store_id)
        if products is None:
            return None
        out: dict[str, dict] = {}
        for pid, pred in products.items():
            daily = pred["daily"][:days]
            sigma = math.sqrt(sum(((d["upper"] - d["lower"]) / (2 * Z_80)) ** 2 for d in daily))
            out[pid] = {
                "daily": daily,
                "history": pred["history"],
                "total": float(sum(d["yhat"] for d in daily)),
                "sigma": float(sigma),
            }
        return {
            "as_of": self.as_of.date().isoformat(),
            "horizon_days": days,
            "model": self.metrics,
            "products": out,
        }


def _prepare(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    for col, key in (("store_id", "store_c"), ("product_id", "product_c"), ("category", "category_c")):
        df[key] = pd.Categorical(df[col], categories=categories[key])
    return df


def _fit(train: pd.DataFrame, objective: str = "tweedie", alpha: float | None = None) -> lgb.LGBMRegressor:
    feats = feature_columns()
    tr = train.dropna(subset=[f"units_lag_{H + 21}", "roll_mean_28"])
    if len(tr) < 50:
        raise ValueError("Not enough history to train the forecaster.")
    cut = tr["date"].max() - pd.Timedelta(days=90)
    fit_rows, val_rows = tr[tr["date"] <= cut], tr[tr["date"] > cut]
    if len(fit_rows) < 30 or len(val_rows) < 10:  # tiny data: no early-stopping split
        fit_rows, val_rows = tr, tr
    params = {
        "objective": objective, "learning_rate": 0.06, "num_leaves": 31, "n_estimators": 500,
        "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
        "verbosity": -1, "n_jobs": 2,
    }
    if objective == "tweedie":
        params["tweedie_variance_power"] = 1.3
    if alpha is not None:
        params["alpha"] = alpha
    model = lgb.LGBMRegressor(**params)
    model.fit(
        fit_rows[feats], fit_rows["units_sold"],
        eval_set=[(val_rows[feats], val_rows["units_sold"])],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    return model


def train(sales: pd.DataFrame, horizon: int = H) -> ForecastModel:
    """`sales`: date, store_id, product_id, category, units_sold (one row per day with sales)."""
    sales = sales.assign(date=pd.to_datetime(sales["date"]))
    daily_total = sales.groupby("date")["units_sold"].sum()
    as_of = complete_as_of(daily_total)

    panel = build_panel(sales, as_of)
    categories = {
        "store_c": sorted(panel["store_id"].unique()),
        "product_c": sorted(panel["product_id"].unique()),
        "category_c": sorted(panel["category"].unique()),
    }
    feats = feature_columns()
    df = _prepare(add_features(panel), categories)

    # ── time-based backtest ─────────────────────────────────────────────────
    cutoff = as_of - pd.Timedelta(days=BACKTEST_DAYS)
    metrics: dict = {"rows": int(len(df)), "series": int(df.groupby(["store_id", "product_id"]).ngroups)}
    train_part, test_part = df[df["date"] <= cutoff], df[df["date"] > cutoff]
    test_part = test_part.dropna(subset=[f"units_lag_{H + 21}", "roll_mean_28"])
    if len(test_part) >= 30 and len(train_part) >= 200:
        bt_point = _fit(train_part)
        bt_low = _fit(train_part, "quantile", 0.1)
        bt_high = _fit(train_part, "quantile", 0.9)
        pred = np.clip(bt_point.predict(test_part[feats]), 0, None)
        lo = np.minimum(np.clip(bt_low.predict(test_part[feats]), 0, None), pred)
        hi = np.maximum(np.clip(bt_high.predict(test_part[feats]), 0, None), pred)
        actual = test_part["units_sold"].to_numpy()
        naive = test_part["naive_364"].fillna(test_part[f"units_lag_{H}"]).fillna(0).to_numpy()
        ma28 = test_part["roll_mean_28"].to_numpy()
        w_model, w_naive, w_ma = wape(actual, pred), wape(actual, naive), wape(actual, ma28)
        metrics.update(
            backtest_days=BACKTEST_DAYS,
            wape=round(w_model, 4),
            wape_naive_364=round(w_naive, 4),
            wape_moving_avg_28=round(w_ma, 4),
            mae=round(float(np.abs(pred - actual).mean()), 3),
            mae_naive=round(float(np.abs(naive - actual).mean()), 3),
            mae_improvement=round(
                1 - float(np.abs(pred - actual).mean()) / max(1e-9, float(np.abs(naive - actual).mean())),
                4,
            ),
            interval_coverage=round(float(((actual >= lo) & (actual <= hi)).mean()), 4),
        )

    # ── final models on everything up to as_of ──────────────────────────────
    point = _fit(df)
    low = _fit(df, "quantile", 0.1)
    high = _fit(df, "quantile", 0.9)

    # ── forecast the next `horizon` days for every series ───────────────────
    future_days = pd.date_range(as_of + pd.Timedelta(days=1), periods=horizon, freq="D")
    base = panel[["store_id", "product_id", "category"]].drop_duplicates()
    future = base.merge(pd.DataFrame({"date": future_days}), how="cross")
    future["units_sold"] = np.nan
    extended = _prepare(add_features(pd.concat([panel, future], ignore_index=True)), categories)
    fut = extended[extended["date"] > as_of]
    y = np.clip(point.predict(fut[feats]), 0, None)
    lo = np.minimum(np.clip(low.predict(fut[feats]), 0, None), y)
    hi = np.maximum(np.clip(high.predict(fut[feats]), 0, None), y)
    fut = fut.assign(yhat=y, lower=lo, upper=hi)

    predictions: dict[str, dict[str, dict]] = {}
    history_start = as_of - pd.Timedelta(days=29)
    for (store, product), g in fut.groupby(["store_id", "product_id"], observed=True):
        past = panel[
            (panel["store_id"] == store) & (panel["product_id"] == product) & (panel["date"] >= history_start)
        ]
        predictions.setdefault(store, {})[product] = {
            "daily": [
                {
                    "date": r.date.date().isoformat(),
                    "yhat": round(float(r.yhat), 2),
                    "lower": round(float(r.lower), 2),
                    "upper": round(float(r.upper), 2),
                }
                for r in g.itertuples()
            ],
            "history": [
                {"date": r.date.date().isoformat(), "units": float(r.units_sold)} for r in past.itertuples()
            ],
        }

    metrics["trained_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    metrics["as_of"] = as_of.date().isoformat()
    return ForecastModel(
        as_of=as_of,
        horizon=horizon,
        point=point,
        low=low,
        high=high,
        categories=categories,
        metrics=metrics,
        predictions=predictions,
        trained_at=metrics["trained_at"],
    )
