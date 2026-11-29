"""Training pipeline — doc sections 11-13 ("Training ka pura process" /
"Training code" / "Natije"). The three functions below (`nearest_offset`,
`add_features`, `fit`) are reproduced verbatim from the doc's code blocks;
everything around them is the harness that loads data/sales_daily.csv, builds
features, splits 2022-2024 train / 2025 test, fits the 5 models and prints
the WAPE/bias comparison table.

Usage:
    python3 train_demo.py 7      # 7-day forecast
    python3 train_demo.py 30     # 30-day forecast
"""

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from calendar_build import EVENT_NAMES, build_calendar

H = int(sys.argv[1]) if len(sys.argv) > 1 else 7
_, EVENT_DATES = build_calendar()
CAL = EVENT_DATES  # doc code calls this CAL[name] -> list[date]


# ----------------------------------------------------------------- doc code, verbatim
def nearest_offset(d, dates, clip=90):
    # sab se qareeb event se signed farq: negative = event guzar chuka
    diffs = [(d - e).days for e in dates]
    off = min(diffs, key=abs)
    return max(-clip, min(clip, -off))


def add_features(df):
    g = df.groupby(["store_id", "product_id"])
    for k in (H, H + 7, H + 14, H + 21):
        df[f"units_lag_{k}"] = g["units_sold"].shift(k)  # kam az kam H din purana
    shifted = g["units_sold"].shift(H)
    df["roll_mean_7"] = shifted.groupby([df.store_id, df.product_id]).transform(
        lambda s: s.rolling(7, min_periods=3).mean()
    )
    df["roll_mean_28"] = shifted.groupby([df.store_id, df.product_id]).transform(
        lambda s: s.rolling(28, min_periods=7).mean()
    )
    for name in EVENT_NAMES:  # ramzan, eid_fitr, eid_adha, diwali, christmas, black_friday, sale_1111
        df[f"{name}_offset"] = df["date"].map(lambda d: nearest_offset(d.date(), CAL[name]))
    return df


def fit(train, feats, exclude_bad, objective="tweedie", alpha=None):
    tr = train.dropna(subset=[f"units_lag_{H + 21}", "roll_mean_28"])
    if exclude_bad:  # anomaly aur 4+ ghante stock-out wali rows target se bahar
        tr = tr[(tr.is_anomaly == 0) & (tr.stockout_hrs < 4)]
    cut = tr.date.max() - pd.Timedelta(days=90)  # aakhri 90 din = early stopping ke liye
    a, b = tr[tr.date <= cut], tr[tr.date > cut]
    p = dict(
        objective=objective, learning_rate=0.05, num_leaves=31, n_estimators=800,
        min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbosity=-1,
    )
    if objective == "tweedie":
        p["tweedie_variance_power"] = 1.3
    if alpha is not None:  # quantile model: 0.1 aur 0.9
        p["alpha"] = alpha
    m = lgb.LGBMRegressor(**p)
    m.fit(
        a[feats], a.units_sold, eval_set=[(b[feats], b.units_sold)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return m


# ----------------------------------------------------------------- harness
BASE = [
    f"units_lag_{H}", f"units_lag_{H + 7}", f"units_lag_{H + 14}", f"units_lag_{H + 21}",
    "roll_mean_7", "roll_mean_28", "dow", "is_weekend", "store_c", "product_c", "category_c",
]
EVENT = [f"{name}_offset" for name in EVENT_NAMES]


def wape(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.abs(pred - actual).sum() / max(1e-9, actual.sum()))


def bias(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return float((pred - actual).sum() / max(1e-9, actual.sum()))


def mae(actual, pred):
    return float(np.abs(np.asarray(pred, float) - np.asarray(actual, float)).mean())


def load_data():
    df = pd.read_csv("data/sales_daily.csv", parse_dates=["date"])
    df = df.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    df["dow"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["store_c"] = df["store_id"].astype("category")
    df["product_c"] = df["product_id"].astype("category")
    df["category_c"] = df["category"].astype("category")
    df["naive_364"] = df.groupby(["store_id", "product_id"])["units_sold"].shift(364)
    return df


def ramzan_window_mask(dates: pd.Series) -> pd.Series:
    """2025 mein Ramzan se 14 din pehle se Eid-ul-Fitr ke 3 din baad tak."""
    ramzan_2025 = [d for d in CAL["ramzan"] if d.year == 2025]
    eid_2025 = [d for d in CAL["eid_fitr"] if d.year == 2025]
    if not ramzan_2025 or not eid_2025:
        return pd.Series(False, index=dates.index)
    lo = pd.Timestamp(min(ramzan_2025)) - pd.Timedelta(days=14)
    hi = pd.Timestamp(max(eid_2025)) + pd.Timedelta(days=3)
    return (dates >= lo) & (dates <= hi)


def main():
    print(f"=== train_demo.py, H={H} days ===")
    df = load_data()
    print("adding features (offsets over 35k rows x 7 events — a few seconds) ...")
    df = add_features(df)

    train = df[df.date.dt.year <= 2024].copy()
    test = df[df.date.dt.year == 2025].copy()
    clean_test = test[(test.is_anomaly == 0) & (test.stockout_hrs < 4)].dropna(
        subset=[f"units_lag_{H + 21}", "roll_mean_28", "naive_364"]
    )
    ramzan_mask = ramzan_window_mask(clean_test["date"])
    print(f"train rows: {len(train):,}  test rows: {len(test):,}  clean test rows: {len(clean_test):,}"
          f"  (of which Ramzan-window: {int(ramzan_mask.sum())})")

    results = {}

    # Qadam 5: 5 models ka muqabla (train 2022-2024, test 2025)
    preds = {}
    preds["Seasonal naive (364d)"] = clean_test["naive_364"].values
    preds["Moving avg 28d"] = clean_test["roll_mean_28"].values

    print("fitting LGBM, bina events ...")
    m1 = fit(train, BASE, exclude_bad=False)
    preds["LGBM, bina events"] = m1.predict(clean_test[BASE])

    print("fitting LGBM + events ...")
    m2 = fit(train, BASE + EVENT, exclude_bad=False)
    preds["LGBM + events"] = m2.predict(clean_test[BASE + EVENT])

    print("fitting LGBM + events + safai ...")
    m3 = fit(train, BASE + EVENT, exclude_bad=True)
    preds["LGBM + events + safai"] = m3.predict(clean_test[BASE + EVENT])

    y = clean_test["units_sold"].values
    y_r = clean_test.loc[ramzan_mask, "units_sold"].values

    print(f"\n{H} din ka forecast. WAPE jitna kam, utna behtar.\n")
    header = f"{'Model':<32}{'WAPE (clean)':>14}{'WAPE (Ramzan)':>16}{'Bias (Ramzan)':>16}"
    print(header)
    print("-" * len(header))
    for name, p in preds.items():
        p_r = p[ramzan_mask.values] if len(p) == len(clean_test) else None
        w, w_r, b_r = wape(y, p), (wape(y_r, p_r) if p_r is not None else float("nan")), (
            bias(y_r, p_r) if p_r is not None else float("nan")
        )
        results[name] = dict(wape=w, wape_ramzan=w_r, bias_ramzan=b_r)
        print(f"{name:<32}{w:>14.3f}{w_r:>16.3f}{b_r:>+16.1%}")

    naive_mae = mae(y, preds["Seasonal naive (364d)"])
    best_mae = mae(y, preds["LGBM + events + safai"])
    mae_cut = 100 * (1 - best_mae / naive_mae)
    print(f"\nNaive MAE: {naive_mae:.3f}  |  LGBM+events+safai MAE: {best_mae:.3f}"
          f"  |  kami: {mae_cut:.1f}%  (target: >=30%)")

    # Asal demand ke muqable (true_demand column — hidden, eval-only, never a feature)
    print("\nAsal demand ke muqable (jo aap ko chahiye):")
    yt = clean_test["true_demand"].values
    for name in ("Seasonal naive (364d)", "LGBM + events", "LGBM + events + safai"):
        p = preds[name]
        print(f"  {name:<28} WAPE vs true_demand={wape(yt, p):.3f}   bias vs true_demand={bias(yt, p):+.1%}")

    # Prediction range: 10% / 90% quantile models, from the safai feature set
    print("\nPrediction range (10%-90% quantile models, LGBM+events+safai features):")
    q_lo = fit(train, BASE + EVENT, exclude_bad=True, objective="quantile", alpha=0.1)
    q_hi = fit(train, BASE + EVENT, exclude_bad=True, objective="quantile", alpha=0.9)
    lo = q_lo.predict(clean_test[BASE + EVENT])
    hi = q_hi.predict(clean_test[BASE + EVENT])
    cov_all = float(((y >= lo) & (y <= hi)).mean())
    cov_ramzan = float(((y_r >= lo[ramzan_mask.values]) & (y_r <= hi[ramzan_mask.values])).mean())
    print(f"  coverage (sab din): {cov_all:.1%}   coverage (Ramzan): {cov_ramzan:.1%}   (target: 80%)")

    return results


if __name__ == "__main__":
    main()
