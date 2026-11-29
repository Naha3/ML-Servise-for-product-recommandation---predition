"""Auto-retrain experiment — doc section 14 "Khud seekhne wala system".

Simulates three retraining strategies through the 12 months of 2025, each
month forecasting only with data known before that month started:

  * static            — trained once on 2022-2024, never touches 2025 data
  * monthly retrain    — retrained at the start of every month on all data so far
  * champion/challenger — retrained monthly, but the new copy only replaces the
    live model if it beats it by >=2% WAPE on the 28 days right before the swap

The drift test (doc: "ek store ke fan ka demand July 2025 se dugna kar diya")
is already baked into data/sales_daily.csv by generate_data.py (Lahore's
prod_fan, from 2025-07-01). We report WAPE for that one series separately for
Jul-Dec, same as the doc's table.
"""

import pandas as pd

from generate_data import FAN_DRIFT_PRODUCT, FAN_DRIFT_STORE
from train_demo import BASE, EVENT, add_features, load_data, wape

FEATS = BASE + EVENT
N_ESTIMATORS_OVERRIDE = 400  # lighter than train_demo's 800 — this is a 12x-repeated experiment


def light_fit(train):
    """Same as train_demo.fit(..., exclude_bad=True) but with fewer trees, so
    refitting 12 times stays fast."""
    import lightgbm as lgb

    tr = train.dropna(subset=["units_lag_28", "roll_mean_28"])
    tr = tr[(tr.is_anomaly == 0) & (tr.stockout_hrs < 4)]
    cut = tr.date.max() - pd.Timedelta(days=90)
    a, b = tr[tr.date <= cut], tr[tr.date > cut]
    m = lgb.LGBMRegressor(
        objective="tweedie", tweedie_variance_power=1.3, learning_rate=0.05, num_leaves=31,
        n_estimators=N_ESTIMATORS_OVERRIDE, min_child_samples=20, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, verbosity=-1,
    )
    m.fit(a[FEATS], a.units_sold, eval_set=[(b[FEATS], b.units_sold)], callbacks=[lgb.early_stopping(30, verbose=False)])
    return m


def month_eval(model, df, year, month):
    sub = df[(df.date.dt.year == year) & (df.date.dt.month == month)]
    sub = sub[(sub.is_anomaly == 0) & (sub.stockout_hrs < 4)].dropna(subset=["units_lag_28", "roll_mean_28"])
    if sub.empty:
        return None, None
    p = model.predict(sub[FEATS])
    return wape(sub.units_sold, p), sub


def window_wape(model, df, end_date, days=28):
    start = end_date - pd.Timedelta(days=days)
    sub = df[(df.date > start) & (df.date <= end_date)]
    sub = sub[(sub.is_anomaly == 0) & (sub.stockout_hrs < 4)].dropna(subset=["units_lag_28", "roll_mean_28"])
    if sub.empty:
        return float("inf")
    return wape(sub.units_sold, model.predict(sub[FEATS]))


def main():
    print("loading + feature engineering (reuses train_demo's add_features, H=7) ...")
    df = load_data()
    df = add_features(df)

    train_2024 = df[df.date.dt.year <= 2024]
    print("fitting the static (2022-2024 only) model ...")
    static_model = light_fit(train_2024)

    monthly_model = {1: static_model}  # Jan uses the same data static already saw
    champion_model = {1: static_model}
    champion_switched = {m: False for m in range(1, 13)}

    champion = static_model
    for month in range(2, 13):
        cutoff = pd.Timestamp(2025, month, 1)
        train_so_far = df[df.date < cutoff]
        print(f"  retraining for 2025-{month:02d} on {len(train_so_far):,} rows up to {cutoff.date()} ...")
        challenger = light_fit(train_so_far)
        monthly_model[month] = challenger

        champ_w = window_wape(champion, df, cutoff - pd.Timedelta(days=1))
        chal_w = window_wape(challenger, df, cutoff - pd.Timedelta(days=1))
        if chal_w <= champ_w * 0.98:  # challenger must be >=2% better to take over
            champion = challenger
            champion_switched[month] = True
        champion_model[month] = champion

    # ---- score each strategy across 2025 ----
    def score(model_by_month, fan_only=False):
        monthly_w, weights = [], []
        for month in range(1, 13):
            model = model_by_month[month]
            sub_df = df
            if fan_only:
                sub_df = df[(df.store_id == FAN_DRIFT_STORE) & (df.product_id == FAN_DRIFT_PRODUCT)]
            w, sub = month_eval(model, sub_df, 2025, month)
            if w is not None:
                monthly_w.append(w)
                weights.append(len(sub))
        import numpy as np
        return float(np.average(monthly_w, weights=weights)), monthly_w

    def score_window(model_by_month, months, fan_only=False):
        preds, actuals = [], []
        for month in months:
            model = model_by_month[month]
            sub_df = df
            if fan_only:
                sub_df = df[(df.store_id == FAN_DRIFT_STORE) & (df.product_id == FAN_DRIFT_PRODUCT)]
            sub = sub_df[(sub_df.date.dt.year == 2025) & (sub_df.date.dt.month == month)]
            sub = sub[(sub.is_anomaly == 0) & (sub.stockout_hrs < 4)].dropna(subset=["units_lag_28", "roll_mean_28"])
            if sub.empty:
                continue
            preds.append(model.predict(sub[FEATS]))
            actuals.append(sub.units_sold.values)
        import numpy as np
        return wape(np.concatenate(actuals), np.concatenate(preds))

    strategies = {
        "Static (kabhi retrain nahi)": {m: static_model for m in range(1, 13)},
        "Har mahine retrain": monthly_model,
        "Champion/challenger": champion_model,
    }

    print(f"\nchampion/challenger switched in: {[m for m, s in champion_switched.items() if s]}")

    print(f"\n{'Tareeqa':<32}{'Saal ka WAPE':>14}{'Jul-Dec WAPE':>14}{'Lahore fan, Jul-Dec':>22}")
    print("-" * 82)
    for name, model_by_month in strategies.items():
        yearly_wape, _ = score(model_by_month)
        h2_wape = score_window(model_by_month, range(7, 13))
        fan_wape = score_window(model_by_month, range(7, 13), fan_only=True)
        print(f"{name:<32}{yearly_wape:>14.3f}{h2_wape:>14.3f}{fan_wape:>22.3f}")


if __name__ == "__main__":
    main()
