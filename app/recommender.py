"""Hybrid customer recommender (docs/10-ai-ml-roadmap.md section 4).

Trained on purchase interactions (user, product, category, weight, ts):

    score(u, i) = w_cf  * CF(u, i)          item-item collaborative filtering
                + w_cat * CategoryAffinity  how much of u's buying is in i's category
                + w_pop * Popularity(i)     recent best sellers (also the cold-start fallback)
                - penalty if u bought i very recently

* Interactions are time-decayed (half-life `half_life_days`), so old taste fades.
* CF = cosine similarity between items on log-damped user x item weights; a user's CF score
  for an item is the similarity-weighted sum of everything they bought.
* Unknown users (no history) get popularity only — the rail is never empty.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

# Tuned on a temporal hold-out of the live orders (scripts/evaluate_recommender.py --tune).
DEFAULT_WEIGHTS = {"cf": 0.55, "category": 0.25, "popularity": 0.20}


@dataclass(frozen=True)
class Recommendation:
    product_id: str
    score: float
    reason: str  # similar_users | category | popular


def _naive_utc(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.tz_localize(None)


class HybridRecommender:
    def __init__(
        self,
        weights: dict[str, float] | None = None,
        half_life_days: float = 120.0,
        recent_days: int = 90,
        repeat_window_days: int = 14,
        repeat_penalty: float = 0.15,
    ) -> None:
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.half_life_days = half_life_days
        self.recent_days = recent_days
        self.repeat_window_days = repeat_window_days
        self.repeat_penalty = repeat_penalty
        self.fitted = False

    # ── training ───────────────────────────────────────────────────────────
    def fit(self, interactions: pd.DataFrame, as_of: pd.Timestamp | None = None) -> HybridRecommender:
        """`interactions`: user_id, product_id, category_id, weight, ts."""
        df = interactions[["user_id", "product_id", "category_id", "weight", "ts"]].copy()
        if df.empty:
            raise ValueError("No interactions to train on.")
        df["ts"] = _naive_utc(df["ts"])
        self.as_of = pd.Timestamp(as_of) if as_of is not None else df["ts"].max()

        age_days = ((self.as_of - df["ts"]).dt.total_seconds() / 86400).clip(lower=0)
        df["w"] = df["weight"].astype(float) * 0.5 ** (age_days / self.half_life_days)

        self.items = sorted(df["product_id"].unique())
        self.users = sorted(df["user_id"].unique())
        self.item_idx = {p: i for i, p in enumerate(self.items)}
        self.user_idx = {u: i for i, u in enumerate(self.users)}

        ui = df["user_id"].map(self.user_idx).to_numpy()
        ii = df["product_id"].map(self.item_idx).to_numpy()
        n_users, n_items = len(self.users), len(self.items)
        R = sparse.coo_matrix((df["w"].to_numpy(), (ui, ii)), shape=(n_users, n_items)).tocsr()

        # damped matrix: stops one heavy buyer dominating the item similarities
        Rl = R.copy()
        Rl.data = np.log1p(Rl.data)
        self._Rl = Rl

        norms = np.sqrt(np.asarray(Rl.multiply(Rl).sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        sim = (Rl.T @ Rl).toarray() / np.outer(norms, norms)
        np.fill_diagonal(sim, 0.0)
        self.sim = sim

        # category affinity
        cat_of_item = df.drop_duplicates("product_id").set_index("product_id")["category_id"]
        self.item_cat = [cat_of_item[p] for p in self.items]
        cats = sorted(set(self.item_cat))
        cat_idx = {c: i for i, c in enumerate(cats)}
        self.item_cat_idx = np.array([cat_idx[c] for c in self.item_cat])
        onehot = sparse.csr_matrix(
            (np.ones(n_items), (np.arange(n_items), self.item_cat_idx)), shape=(n_items, len(cats))
        )
        C = (R @ onehot).toarray()
        row_max = C.max(axis=1, keepdims=True)
        row_max[row_max == 0] = 1.0
        self.cat_affinity = C / row_max

        # recent popularity
        recent = df[df["ts"] > self.as_of - pd.Timedelta(days=self.recent_days)]
        pop = recent.groupby("product_id")["weight"].sum()
        if pop.empty:  # nothing recent: fall back to all-time
            pop = df.groupby("product_id")["weight"].sum()
        pop = np.log1p(pop.reindex(self.items).fillna(0.0).to_numpy())
        self.popularity = pop / pop.max() if pop.max() > 0 else pop

        # when each user last bought each item (for the repeat penalty)
        last = df.groupby(["user_id", "product_id"])["ts"].max()
        self._last_bought: dict[str, dict[int, pd.Timestamp]] = {}
        for (u, p), ts in last.items():
            self._last_bought.setdefault(u, {})[self.item_idx[p]] = ts

        self.n_interactions = len(df)
        self.fitted = True
        return self

    # ── inference ──────────────────────────────────────────────────────────
    def _components(self, user_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.items)
        pop = self.popularity
        u = self.user_idx.get(user_id)
        if u is None:
            return np.zeros(n), np.zeros(n), pop
        r = self._Rl.getrow(u).toarray().ravel()
        cf = r @ self.sim
        if cf.max() > 0:
            cf = cf / cf.max()
        cat = self.cat_affinity[u][self.item_cat_idx]
        return cf, cat, pop

    def recommend(
        self, user_id: str, k: int = 10, exclude: set[str] | None = None
    ) -> list[Recommendation]:
        cf, cat, pop = self._components(user_id)
        w = self.weights
        parts = np.vstack([w["cf"] * cf, w["category"] * cat, w["popularity"] * pop])
        score = parts.sum(axis=0)

        for idx, ts in self._last_bought.get(user_id, {}).items():
            if (self.as_of - ts).days <= self.repeat_window_days:
                score[idx] -= self.repeat_penalty

        skip = {self.item_idx[p] for p in (exclude or set()) if p in self.item_idx}
        reasons = ("similar_users", "category", "popular")
        out: list[Recommendation] = []
        for idx in np.argsort(-score):
            if int(idx) in skip:
                continue
            out.append(
                Recommendation(self.items[idx], float(score[idx]), reasons[int(parts[:, idx].argmax())])
            )
            if len(out) == k:
                break
        return out

    def similar(self, product_id: str, k: int = 4) -> list[Recommendation]:
        """Items most often bought by the same people, with a small same-category nudge."""
        i = self.item_idx.get(product_id)
        if i is None:
            return []
        s = self.sim[i].copy()
        s = s + 0.05 * (self.item_cat_idx == self.item_cat_idx[i])
        s[i] = -1.0
        top = np.argsort(-s)[:k]
        return [Recommendation(self.items[j], float(s[j]), "similar_items") for j in top if s[j] > 0]
