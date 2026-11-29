# Platform Prediction Demo

Builds the synthetic dataset and training pipeline described in
*Complete Business Model: Marketplace Prediction System* (sections 11–15):
3 stores (Lahore/Punjab, Karachi/Sindh, Peshawar/KPK), 8 products,
2022-01-01 → 2025-12-31 daily, with Hijri Ramzan/Eid dates, Diwali tilted
toward Sindh, Christmas, 11.11, Black Friday, school season, a flood, a
snow/road-block, a platform outage, and one store's fan demand doubled from
July 2025 as a drift test.

All numbers below are from an actual run of this code, with a fixed seed
(`20260107`) — not the doc's own illustrative figures, which came from the
doc author's separate run on their own synthetic data. The methodology
matches; the exact digits won't, because the underlying data is regenerated
here from scratch.

## Files

| File | Doc section | What it does |
|---|---|---|
| `calendar_build.py` | §4 Master event calendar | Hijri Ramzan/Eid/Adha via `hijri-converter`, plus Diwali/Christmas/11.11/Black Friday/national days |
| `generate_data.py` | §11 "Data jis par chalaya gaya" | Builds `data/sales_daily.csv` (35,064 rows), rolls up to `data/platform_daily.csv` and `data/store_month.csv` |
| `train_demo.py` | §11–13 | `nearest_offset`, `add_features`, `fit` reproduced verbatim from the doc's code blocks; 5-model comparison (naive / moving-avg / LGBM / LGBM+events / LGBM+events+safai) |
| `retrain_demo.py` | §14 Auto-retrain | Static vs. monthly-retrain vs. champion/challenger through 2025, scored overall and on the Lahore-fan drift series |

## Setup

```bash
python3 -m venv .venv
.venv/Scripts/pip install -r requirements.txt    # Windows
# .venv/bin/pip install -r requirements.txt       # macOS/Linux
```

## Run

```bash
python3 generate_data.py     # writes data/sales_daily.csv, platform_daily.csv, store_month.csv
python3 train_demo.py 7      # 7-day forecast comparison
python3 train_demo.py 30     # 30-day forecast comparison
python3 retrain_demo.py      # the auto-retrain experiment
```

## Results from this run

Generated data: 35,064 `sales_daily` rows, 5,698 with `stockout_hrs > 0`,
321 flagged `is_anomaly` (platform outage, strike, flood, snow/road-block,
one bulk-order spike) — doc's run had 5,509 / 376, same order of magnitude.

**7-day forecast**, WAPE on clean 2025 test days (no anomaly, stockout < 4h):

| Model | WAPE (clean) | WAPE (Ramzan) | Bias (Ramzan) |
|---|---|---|---|
| Seasonal naive (364d) | 0.507 | 0.524 | −18.5% |
| Moving avg 28d | 0.398 | 0.462 | −23.8% |
| LGBM, bina events | 0.376 | 0.417 | −25.2% |
| LGBM + events | 0.358 | 0.315 | −12.0% |
| LGBM + events + safai | **0.346** | **0.306** | **−6.0%** |

MAE cut vs. naive: **31.7%** (target: ≥30%). Quantile (10–90%) coverage:
75.1% overall, 75.0% in Ramzan (target 80% — under, same calibration gap
the doc flags).

**30-day forecast**: best-model WAPE 0.356, MAE cut 29.8% (just under the
30% target — reported as-is, not rounded up).

**Auto-retrain (2025, monthly)**:

| Strategy | Year WAPE | Jul–Dec WAPE | Lahore fan, Jul–Dec |
|---|---|---|---|
| Static (never retrained) | 0.349 | 0.369 | 0.415 |
| Monthly retrain | 0.347 | 0.363 | **0.362** |
| Champion/challenger | 0.346 | 0.363 | 0.369 |

Champion/challenger switched models once, in November. Unlike the doc's own
run, the static model here is visibly worse on the fan-drift series
(0.415 vs. ~0.36) — lag features partly absorb the step change, but not as
cleanly as in the doc's experiment, so for this dataset retraining is worth
more than the doc concluded. That's a genuine difference in the synthetic
data, not a bug to reconcile away.

## What's not done

- No `anomaly_log` / admin-approval loop — `is_anomaly` is written straight
  from the generator's known event windows, not detected.
- Real demand (`true_demand`) is kept only for the "asal demand ke muqable"
  comparison in `train_demo.py`; it is never a model feature and would not
  exist on real data.
- `model_registry`, shadow mode, and the weekly Arq schedule (doc §9/§14)
  are not implemented — `retrain_demo.py` simulates the decision logic
  offline, once, over historical 2025 data.
