# Offline evaluation of the ML models

**Status:** results from the models that are actually built (`ml-service/`, Nov 2026). Every number below was produced by code in this project and can be reproduced (commands at the end). Search (Meilisearch) and the behaviour-analytics / assistant modules (M3 / M4) are **not built yet**, so they have no results here.

> **Read this first — what the numbers can and cannot claim.** The live demo database was seeded from synthetic daily sales totals and the resulting orders were assigned to customers at random. There is therefore **no individual taste to learn** in it, and the recommender cannot beat popularity there. That is reported honestly below. The personalised parts of the recommender are demonstrated on the behaviour dataset (`data/processed/events`), which does contain taste structure. Neither dataset is real shopper data.

## 1. M1 — Customer recommender

**Method:** hybrid of item-item collaborative filtering (cosine on log-damped, time-decayed purchase weights), category affinity and recent popularity; weights tuned by grid search on a **validation window that precedes the test window**. Unknown users get popularity.
**Protocol:** temporal split — train on everything before a cut-off, hold out the last **60 days**; for each user with history, recommend top-10 and compare with what they bought / carted in the held-out window. Metrics: Precision@10, Recall@10, NDCG@10, Hit-rate@10, catalogue coverage.

### 1.1 Behaviour dataset (`data/processed/events/recommendation_events.csv`)
2,000 users, 80 products, 148,704 events (search 1 · click 2 · view 3 · wishlist 5 · add-to-cart 8 · purchase 15). Relevant item = bought or added to cart in the test window. 728 evaluated users.

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit-rate@10 | Coverage |
|---|---|---|---|---|---|
| Popularity (baseline) | 0.034 | 0.212 | 0.118 | 0.308 | 0.237 |
| Item-item CF | 0.077 | 0.438 | 0.250 | 0.559 | 1.000 |
| Category affinity | 0.080 | 0.450 | 0.237 | 0.547 | 1.000 |
| **Hybrid (tuned: CF 0.0 · category 0.2 · popularity 0.8)** | **0.080** | **0.460** | **0.271** | **0.567** | 1.000 |

Hybrid vs popularity: Precision@10 **+135%** (objective was ≥ +25%), NDCG@10 2.3×, hit-rate 0.31 → 0.57.

### 1.2 Live demo orders (core-api database)
300 customers, 24 products (8 products × 3 stores), 63,986 purchase lines, data complete to 2025-12-31. 298 evaluated users.

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit-rate@10 | Coverage |
|---|---|---|---|---|---|
| Popularity | 0.378 | 0.522 | 0.498 | 0.970 | 0.625 |
| Item-item CF | 0.372 | 0.511 | 0.465 | 0.970 | 0.875 |
| Category affinity | 0.312 | 0.429 | 0.387 | 0.963 | 0.875 |
| Hybrid (tuned → popularity 1.0) | 0.378 | 0.522 | 0.498 | 0.970 | 0.625 |

The tuner picked pure popularity, which is the correct decision for data without individual preference (adding CF or category only added noise). With a catalogue of 24 items and top-10 lists, hit-rate is near 1.0 for every method, so this table is not a useful discriminator — the behaviour dataset above is.

## 2. M2 — Demand forecaster

**Method:** one global LightGBM model for every (store, product), **direct 30-day horizon** (all lag / rolling features ≥ 30 days old), Tweedie loss for the point forecast and 10% / 90% quantile models for the band; calendar features include Ramzan / Eid / Diwali / Christmas / Black Friday / 11.11 distance.
**Protocol:** time-based backtest — fit on everything except the last **90 days**, score those 90 days. Data: 24 store×product series, 35,054 daily rows, complete to 2025-12-31. WAPE = Σ|forecast − actual| / Σ actual (lower is better).

| Method | WAPE | MAE |
|---|---|---|
| Same day last year (naive 364) | 0.735 | 4.04 |
| Moving average, 28 days | 0.565 | — |
| **LightGBM (proposed)** | **0.548** | **3.02** |

- MAE is **25.4%** below the last-year baseline (objective was ≥ 30% — **not met** on this data).
- The 10–90% band contains **73.9%** of real days (nominal 80%): slightly under-confident-width, the same calibration gap seen in `platform-prediction-demo`.
- `platform-prediction-demo` (cleaner CSV, stock-out and anomaly days filtered out of training and scoring) reports WAPE **0.356** and a 29.8% MAE cut for the 30-day horizon. The live-order version scores worse because orders carry no stock-out / anomaly flags and ~12% of orders are cancelled or refunded (excluded from demand).
- Not evaluated: SARIMA / Prophet (listed in the design, not built).

### 2.1 What a store owner gets
From the forecast and live stock the platform derives **coverage** (`stock / forecast`), **risk** (HIGH < 0.7 ≤ MEDIUM ≤ 1.0 < LOW) and **reorder quantity** (`forecast + 1.65·σ − stock`). Example (Karachi demo store, forecast from 2026-01-01): 7 of 8 products HIGH risk, 748 units to reorder.

## 3. Limitations (state these in the report)
- Orders only: the shop records no views / clicks / searches / cart events yet, so the recommender learns from purchases, not browsing.
- Synthetic data: results measure the method on generated data, not real customers.
- Stock-outs are not modelled: a day with zero sales because the shelf was empty looks like zero demand.
- Forecast origin is the last complete data day (2025-12-31 for the demo data), not "today".
- In-memory models: retrained on start-up and every 6 hours (~1 minute); not persisted to a model registry.

## 4. How to reproduce

```powershell
# recommender, behaviour dataset (tunes weights on a validation window)
cd ml-service
.venv\Scripts\python scripts\evaluate_recommender.py --source events --tune
# recommender, live orders (core-api must be running)
.venv\Scripts\python scripts\evaluate_recommender.py --source live
# live numbers for both models, as shown on the admin "Recommendations" page
curl -H "X-Internal-Key: <INTERNAL_API_KEY>" http://localhost:8001/status
# forecaster on the clean CSV
cd experiments\demand-prediction; python train_demo.py 30
```
Unit tests for both models: `ml-service/tests` (15 tests).
