import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def clustered_interactions() -> pd.DataFrame:
    """Two taste clusters: 'A' people buy a1-a3, 'B' people buy b1-b3. Dates run 200 days."""
    rng = np.random.default_rng(1)
    rows = []
    start = pd.Timestamp("2025-01-01")
    for cluster, prefix in (("A", "a"), ("B", "b")):
        for u in range(30):
            for day in range(0, 200, 10):
                for item in rng.choice([1, 2, 3], size=2, replace=False):
                    rows.append(
                        (f"{cluster}{u}", f"{prefix}{item}", f"cat_{cluster}", 1.0,
                         start + pd.Timedelta(days=day + int(rng.integers(0, 9))))
                    )
    return pd.DataFrame(rows, columns=["user_id", "product_id", "category_id", "weight", "ts"])


@pytest.fixture
def weekly_sales() -> pd.DataFrame:
    """2 stores x 2 products, 3 years of daily sales with a weekly rhythm and a trend,
    plus a sparse trickle of 'test orders' after the real history ends."""
    rng = np.random.default_rng(7)
    days = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    rows = []
    for store in ("str_1", "str_2"):
        for product, base, cat in (("p_fan", 8.0, "appliances"), ("p_rice", 14.0, "grocery")):
            for i, d in enumerate(days):
                lam = base * (1 + 0.3 * (d.day_of_week >= 5)) * (1 + 0.0004 * i)
                units = int(rng.poisson(lam))
                if units:
                    rows.append((d, store, product, cat, units, units * 100, 100))
    # a few stray orders much later (like manual test orders on a live site)
    for d in pd.date_range("2025-06-01", periods=3, freq="30D"):
        rows.append((d, "str_1", "p_fan", "appliances", 1, 100, 100))
    return pd.DataFrame(
        rows, columns=["date", "store_id", "product_id", "category", "units_sold", "revenue", "list_price"]
    )
