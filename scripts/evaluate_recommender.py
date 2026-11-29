"""Offline evaluation of the recommender (docs/10-ai-ml-roadmap.md section 8).

    python scripts/evaluate_recommender.py --source live      # purchases in the running core-api
    python scripts/evaluate_recommender.py --source events    # data/processed/events CSV

Temporal split (last N days held out), users with history only, metrics at k:
Precision, Recall, NDCG, HitRate, catalogue coverage — for Popularity, Item-item CF,
Category affinity and the Hybrid. `--tune` picks the hybrid weights on a validation window
that comes BEFORE the test window.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import backend_client  # noqa: E402
from app.evaluation import evaluate, tune_weights  # noqa: E402

EVENTS_CSV = (
    Path(__file__).resolve().parents[1]
    / "data" / "processed" / "events" / "recommendation_events.csv"
)
# docs/10 section 4.2 interaction weights
EVENT_WEIGHT = {"search": 1, "click": 2, "view": 3, "wishlist": 5, "add_to_cart": 8, "purchase": 15}


def load_events() -> pd.DataFrame:
    ev = pd.read_csv(EVENTS_CSV, parse_dates=["event_ts"])
    ev = ev[ev["user_id"].notna() & ev["product_id"].notna() & ev["event_type"].isin(EVENT_WEIGHT)]
    return pd.DataFrame(
        {
            "user_id": ev["user_id"],
            "product_id": ev["product_id"],
            "category_id": ev["category_id"].fillna("unknown"),
            "weight": ev["event_type"].map(EVENT_WEIGHT).astype(float),
            "ts": ev["event_ts"],
            "event_type": ev["event_type"],
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["live", "events"], default="live")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--test-days", type=int, default=60)
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()

    if args.source == "events":
        inter = load_events()
        # "relevant" = what the user actually bought / carted in the test window
        min_test_weight = 8.0
    else:
        inter = backend_client.fetch_interactions()
        min_test_weight = 0.0
    print(f"{args.source}: {len(inter):,} interactions, {inter['user_id'].nunique():,} users, "
          f"{inter['product_id'].nunique():,} products")

    weights = None
    if args.tune:
        weights, val = tune_weights(inter, k=args.k, test_days=args.test_days)
        print(f"tuned weights {weights} (validation ndcg@{args.k} = {val:.3f})")

    report = evaluate(inter, k=args.k, test_days=args.test_days, weights=weights,
                      min_test_weight=min_test_weight)
    cols = [f"precision@{args.k}", f"recall@{args.k}", f"ndcg@{args.k}", f"hitrate@{args.k}", "coverage"]
    print(f"\n{'model':22s}" + "".join(f"{c:>14s}" for c in cols) + f"{'users':>8s}")
    for name, m in report.items():
        print(f"{name:22s}" + "".join(f"{m[c]:14.3f}" for c in cols) + f"{m['users']:8d}")


if __name__ == "__main__":
    main()
