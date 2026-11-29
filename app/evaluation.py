"""Offline evaluation of the recommender on a TEMPORAL split (docs/10 section 8).

Train on everything before a cut-off, then ask: of the products each user really bought
in the next `test_days`, how many did the top-k list contain? Random splits would leak the
future, so they are never used.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from app.recommender import HybridRecommender

VARIANTS: dict[str, dict[str, float]] = {
    "Popularity": {"cf": 0.0, "category": 0.0, "popularity": 1.0},
    "Item-item CF": {"cf": 1.0, "category": 0.0, "popularity": 0.0},
    "Category affinity": {"cf": 0.0, "category": 1.0, "popularity": 0.0},
}


def _metrics(recs: dict[str, list[str]], truth: dict[str, set[str]], k: int, n_items: int) -> dict:
    p, r, ndcg, hit = [], [], [], []
    shown: set[str] = set()
    for user, relevant in truth.items():
        top = recs.get(user, [])[:k]
        shown.update(top)
        hits = [1 if x in relevant else 0 for x in top]
        n_hit = sum(hits)
        p.append(n_hit / k)
        r.append(n_hit / len(relevant))
        dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
        idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
        ndcg.append(dcg / idcg if idcg else 0.0)
        hit.append(1.0 if n_hit else 0.0)
    return {
        f"precision@{k}": float(np.mean(p)),
        f"recall@{k}": float(np.mean(r)),
        f"ndcg@{k}": float(np.mean(ndcg)),
        f"hitrate@{k}": float(np.mean(hit)),
        "coverage": len(shown) / max(1, n_items),
        "users": len(truth),
    }


def temporal_split(
    inter: pd.DataFrame, test_days: int, as_of: pd.Timestamp | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    ts = pd.to_datetime(inter["ts"], utc=True).dt.tz_localize(None)
    end = pd.Timestamp(as_of) if as_of is not None else ts.max()
    cutoff = end - pd.Timedelta(days=test_days)
    inter = inter.assign(ts=ts)
    train = inter[inter["ts"] <= cutoff]
    test = inter[(inter["ts"] > cutoff) & (inter["ts"] <= end)]
    return train, test, cutoff


def evaluate(
    inter: pd.DataFrame,
    k: int = 10,
    test_days: int = 60,
    as_of: pd.Timestamp | None = None,
    weights: dict[str, float] | None = None,
    min_test_weight: float = 0.0,
) -> dict[str, dict]:
    """Metrics for each variant + the hybrid, on users who have BOTH history and test buys."""
    train, test, cutoff = temporal_split(inter, test_days, as_of)
    test = test[test["weight"] >= min_test_weight]
    truth = {
        u: set(g["product_id"]) for u, g in test.groupby("user_id") if u in set(train["user_id"])
    }
    if not truth:
        return {}
    n_items = train["product_id"].nunique()
    results: dict[str, dict] = {}
    models = {**VARIANTS, "Hybrid (proposed)": weights or None}
    for name, w in models.items():
        model = HybridRecommender(weights=w).fit(train, as_of=cutoff)
        recs = {u: [r.product_id for r in model.recommend(u, k)] for u in truth}
        results[name] = _metrics(recs, truth, k, n_items)
    return results


def tune_weights(
    inter: pd.DataFrame, k: int = 10, test_days: int = 60, step: float = 0.1
) -> tuple[dict[str, float], float]:
    """Grid-search the hybrid weights on a VALIDATION window that precedes the test window,
    so the final test numbers are never used for tuning."""
    ts = pd.to_datetime(inter["ts"], utc=True).dt.tz_localize(None)
    val_end = ts.max() - pd.Timedelta(days=test_days)
    train, val, cutoff = temporal_split(inter, test_days, val_end)
    truth = {u: set(g["product_id"]) for u, g in val.groupby("user_id") if u in set(train["user_id"])}
    n_items = train["product_id"].nunique()
    steps = int(round(1 / step))
    best, best_score = None, -1.0
    for a, b in itertools.product(range(steps + 1), repeat=2):
        if a + b > steps:
            continue
        w = {"cf": a * step, "category": b * step, "popularity": (steps - a - b) * step}
        model = HybridRecommender(weights=w).fit(train, as_of=cutoff)
        recs = {u: [r.product_id for r in model.recommend(u, k)] for u in truth}
        score = _metrics(recs, truth, k, n_items)[f"ndcg@{k}"]
        if score > best_score:
            best, best_score = w, score
    return best or {}, best_score
