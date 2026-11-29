"""Synthetic sales_daily generator — doc section 11 "Data jis par chalaya gaya":
3 stores (Lahore/Punjab, Karachi/Sindh, Peshawar/KPK), 8 products,
2022-01-01 .. 2025-12-31 daily -> 3 x 8 x 1461 = 35,064 rows.

Builds in, on purpose, every scenario the doc names: Ramzan/Eid 10-11 days
earlier each year (Hijri calendar does that on its own), Diwali heavier in
Sindh, Christmas -> cake, mausam -> fan, school bag for back-to-school, shadi
season -> formal wear, a flood, a strike, a platform outage, and one store's
fan demand doubled from July 2025 to give the drift test (section 14)
something real to find.

`true_demand` is kept only for section 13's "asal demand ke muqable" eval —
it is never used as a model feature.
"""

import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

from calendar_build import DATES, build_calendar

CAL, EVENT_DATES = build_calendar()
RNG_SEED = 20260107
rng = np.random.default_rng(RNG_SEED)
pyrng = random.Random(RNG_SEED)

STORES = [
    dict(store_id="str_LHR", name="Lahore Store", region="Punjab", base_mult=1.15),
    dict(store_id="str_KHI", name="Karachi Store", region="Sindh", base_mult=1.00),
    dict(store_id="str_PSH", name="Peshawar Store", region="KPK", base_mult=0.70),
]
STORE_IDS = [s["store_id"] for s in STORES]
REGION_OF = {s["store_id"]: s["region"] for s in STORES}

PRODUCTS = [
    dict(product_id="prod_fan", name="Ceiling Fan", category="appliances", price=4500,
         base_units=6.0, tags=("summer",)),
    dict(product_id="prod_kurta", name="Cotton Kurta", category="fashion", price=2200,
         base_units=5.0, tags=("eid",)),
    dict(product_id="prod_lawn", name="Lawn Suit 3-Piece", category="fashion", price=3500,
         base_units=4.0, tags=("eid", "summer")),
    dict(product_id="prod_dryfruit", name="Dry Fruits Box", category="grocery", price=1800,
         base_units=4.5, tags=("ramzan_food", "eid")),
    dict(product_id="prod_bag", name="School Backpack", category="fashion", price=2600,
         base_units=3.5, tags=("school",)),
    dict(product_id="prod_cake", name="Plum Cake", category="grocery", price=1200,
         base_units=3.0, tags=("christmas",)),
    dict(product_id="prod_bat", name="Cricket Bat", category="sports", price=3800,
         base_units=2.5, tags=("commercial",)),
    dict(product_id="prod_rice", name="Basmati Rice 5kg", category="grocery", price=1500,
         base_units=8.0, tags=("ramzan_food", "staple")),
]
PRODUCT_IDS = [p["product_id"] for p in PRODUCTS]

DOW_MULT = [1.00, 0.95, 0.95, 1.00, 1.10, 1.30, 1.20]  # Mon..Sun

# ---- anomaly windows (doc section 5: platform / region / store / product) ----
PLATFORM_OUTAGE_DAYS = {date(2023, 11, 14), date(2025, 11, 14)}          # our own site down
FLOOD_DAYS_KHI = {date(2022, 9, d) for d in range(1, 8)} | {date(2025, 8, d) for d in range(24, 31)}  # Sindh monsoon flood
SNOW_BLOCK_DAYS_PSH = {date(2023, 1, d) for d in range(10, 16)} | {date(2024, 1, d) for d in range(18, 23)}  # KPK barfbari/rasta band
STRIKE_DAYS = {date(2023, 5, 10), date(2023, 5, 11), date(2024, 10, 2)}  # hartal/curfew style disruption, platform-wide
BULK_ORDER_SPIKE = {("str_LHR", "prod_rice", date(2024, 6, 15))}        # product-level anomaly, one-off bulk order

FAN_DRIFT_STORE = "str_LHR"
FAN_DRIFT_PRODUCT = "prod_fan"
FAN_DRIFT_START = date(2025, 7, 1)


def season_mult(cat: str, tags: tuple, c: dict, region: str) -> float:
    m = 1.0
    if c["event"] == "ramzan":
        m += {"grocery": 0.45, "fashion": 0.1}.get(cat, 0.0)
        if "ramzan_food" in tags:
            m += 0.9
    pre_eid = 0 <= (_nearest_eid_fitr(c["date"]) - c["date"]).days <= 10
    if pre_eid:
        m += {"fashion": 0.8, "grocery": 0.3}.get(cat, 0.05)
        if "eid" in tags:
            m += 0.9
    if c["event"] == "eid_ul_fitr":
        m *= 0.55  # platform goes quiet on the day itself
    if c["event"] == "eid_ul_adha":
        m += {"grocery": 0.3, "fashion": 0.15}.get(cat, 0.0)
    if c["event"] == "diwali":
        m += 0.4 if region == "Sindh" else 0.05  # doc: "chhota, region-wise (Sindh)"
    if c["event"] == "christmas" and "christmas" in tags:
        m += 3.0
    if c["event"] in ("black_friday", "sale_11_11"):
        m += 0.9
    if c["season"] == "garmi" and "summer" in tags:
        m += 0.6
    if c["is_school_season"] and "school" in tags:
        m += 1.4
    if c["is_shadi_season"] and cat == "fashion":
        m += 0.25
    return max(0.15, m)


_EID_FITR_SORTED = EVENT_DATES["eid_fitr"]


def _nearest_eid_fitr(d: date) -> date:
    future = [e for e in _EID_FITR_SORTED if e >= d]
    return future[0] if future else _EID_FITR_SORTED[-1]


def build_rows():
    rows = []
    for store in STORES:
        sid, region, smult = store["store_id"], store["region"], store["base_mult"]
        region_tilt = {"Sindh": {"grocery": 1.05}, "Punjab": {"fashion": 1.1}, "KPK": {}}.get(region, {})
        for prod in PRODUCTS:
            pid, cat, tags, base, price = (
                prod["product_id"], prod["category"], prod["tags"], prod["base_units"], prod["price"]
            )
            tilt = region_tilt.get(cat, 1.0)
            level = base
            for i, d in enumerate(DATES):
                c = CAL[d]
                drift = 2.0 if (sid == FAN_DRIFT_STORE and pid == FAN_DRIFT_PRODUCT and d >= FAN_DRIFT_START) else 1.0
                trend = 1.0 + 0.00015 * i  # slow organic growth over 4 years
                lam = (
                    level * smult * tilt * DOW_MULT[c["dow"]]
                    * season_mult(cat, tags, c, region)
                    * trend * drift
                )
                noise = np.exp(rng.normal(0, 0.18))
                true_demand = max(0.0, lam * noise)

                is_anomaly, anomaly_type, stockout_hrs = 0, "", 0

                if d in PLATFORM_OUTAGE_DAYS:
                    is_anomaly, anomaly_type = 1, "platform_outage"
                    true_demand *= 0.05  # the site itself was down, not low demand
                elif d in STRIKE_DAYS:
                    is_anomaly, anomaly_type = 1, "strike"
                    true_demand *= 0.35
                elif region == "Sindh" and d in FLOOD_DAYS_KHI:
                    is_anomaly, anomaly_type = 1, "flood"
                    true_demand *= 0.4
                    stockout_hrs = int(rng.integers(8, 24))
                elif region == "KPK" and d in SNOW_BLOCK_DAYS_PSH:
                    is_anomaly, anomaly_type = 1, "road_block_snow"
                    true_demand *= 0.6
                    stockout_hrs = int(rng.integers(6, 20))
                elif (sid, pid, d) in BULK_ORDER_SPIKE:
                    is_anomaly, anomaly_type = 1, "bulk_order"
                    true_demand *= 4.0

                if not is_anomaly and rng.random() < 0.16:  # ordinary stock-outs, not anomalies
                    stockout_hrs = int(rng.integers(2, 20))

                if stockout_hrs:
                    units_sold = int(rng.poisson(max(0.05, true_demand * (1 - stockout_hrs / 24))))
                else:
                    units_sold = int(rng.poisson(max(0.05, true_demand)))

                discount_pct = 0.1 if c["event"] in ("black_friday", "sale_11_11") else (
                    0.08 if (c["event"] == "ramzan") else 0.0
                )
                views = int(max(units_sold, round((units_sold + 1) * rng.uniform(6, 14))))

                rows.append((
                    d, sid, region, pid, cat, units_sold, round(true_demand, 3), price,
                    discount_pct, stockout_hrs, views, is_anomaly, anomaly_type, c["event"], c["religion"],
                ))

    df = pd.DataFrame(rows, columns=[
        "date", "store_id", "region", "product_id", "category", "units_sold", "true_demand",
        "price", "discount_pct", "stockout_hrs", "views", "is_anomaly", "anomaly_type", "event", "religion",
    ])
    return df


def build_platform_daily(sales: pd.DataFrame) -> pd.DataFrame:
    g = sales.groupby("date")
    out = g.apply(lambda d: pd.Series({
        "orders": int(d["units_sold"].sum()),
        "gmv_pkr": int((d["units_sold"] * d["price"] * (1 - d["discount_pct"])).sum()),
        "active_stores": d.loc[d["units_sold"] > 0, "store_id"].nunique(),
        "zero_result_pct": round(100 * (d["units_sold"] == 0).mean(), 1),
        "event": d["event"].iloc[0],
        "religion": d["religion"].iloc[0],
        "is_anomaly": int(d["is_anomaly"].max()),
        "anomaly_type": ",".join(sorted(set(t for t in d["anomaly_type"] if t))) or "",
    }), include_groups=False).reset_index()
    return out


PLAN_BY_STORE = {"str_LHR": "diamond", "str_KHI": "silver", "str_PSH": "free"}
COMMISSION_BPS = {"diamond": 150, "gold": 300, "silver": 500, "free": 1000}
SUBSCRIPTION_PKR = {"diamond": 12000, "gold": 6000, "silver": 2500, "free": 0}


def build_store_month(sales: pd.DataFrame) -> pd.DataFrame:
    sales = sales.copy()
    sales["month"] = sales["date"].apply(lambda d: f"{d.year:04d}-{d.month:02d}")
    g = sales.groupby(["store_id", "month"])
    rows = []
    for (sid, month), d in g:
        plan = PLAN_BY_STORE[sid]
        gmv = int((d["units_sold"] * d["price"] * (1 - d["discount_pct"])).sum())
        bps = COMMISSION_BPS[plan]
        rows.append(dict(
            store_id=sid, plan=plan, month=month,
            orders=int(d["units_sold"].sum()), gmv_pkr=gmv,
            commission_bps=bps, commission_pkr=gmv * bps // 10000,
            subscription_pkr=SUBSCRIPTION_PKR[plan],
        ))
    return pd.DataFrame(rows)


def main():
    print("building calendar + sales_daily ...")
    sales = build_rows()
    print(f"  {len(sales):,} rows  |  stockout rows: {(sales.stockout_hrs > 0).sum():,}"
          f"  |  anomaly rows: {(sales.is_anomaly == 1).sum():,}")
    sales.to_csv("data/sales_daily.csv", index=False)

    platform_daily = build_platform_daily(sales)
    platform_daily.to_csv("data/platform_daily.csv", index=False)
    print(f"  platform_daily: {len(platform_daily)} rows -> data/platform_daily.csv")

    store_month = build_store_month(sales)
    store_month.to_csv("data/store_month.csv", index=False)
    print(f"  store_month: {len(store_month)} rows -> data/store_month.csv")

    print("\nsample sales_daily:")
    print(sales.head(5).to_string(index=False))
    print("\nsample platform_daily (first 5):")
    print(platform_daily.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
