import pandas as pd

from app.data_utils import complete_as_of
from app.forecaster import train


def test_complete_as_of_ignores_a_sparse_trailing_trickle():
    idx = pd.date_range("2025-01-01", periods=100, freq="D")
    vol = pd.Series(50.0, index=idx)
    vol.loc[idx[-3:]] = 1.0  # last 3 days: only a couple of stray test orders
    assert complete_as_of(vol) == idx[-4]


def test_forecast_shape_bounds_and_as_of(weekly_sales):
    model = train(weekly_sales)

    # the stray 2025 orders must not drag the forecast origin out of the real history
    assert model.as_of == pd.Timestamp("2024-12-31")
    assert set(model.predictions) == {"str_1", "str_2"}

    result = model.for_store("str_1", 30)
    assert result["horizon_days"] == 30 and result["as_of"] == "2024-12-31"
    fan = result["products"]["p_fan"]
    assert len(fan["daily"]) == 30
    assert fan["daily"][0]["date"] == "2025-01-01"
    assert len(fan["history"]) == 30
    for d in fan["daily"]:
        assert 0 <= d["lower"] <= d["yhat"] <= d["upper"]
    assert fan["total"] > 0 and fan["sigma"] >= 0
    # an 8/day product over 30 days: forecast should be the right order of magnitude
    assert 120 < fan["total"] < 500

    short = model.for_store("str_1", 7)["products"]["p_fan"]
    assert len(short["daily"]) == 7 and short["total"] < fan["total"]


def test_backtest_metrics_are_reported_and_beat_the_naive_baseline(weekly_sales):
    metrics = train(weekly_sales).metrics
    for key in ("wape", "wape_naive_364", "wape_moving_avg_28", "mae_improvement", "interval_coverage"):
        assert key in metrics
    assert metrics["wape"] < 0.5
    assert metrics["wape"] <= metrics["wape_naive_364"]


def test_unknown_store_has_no_forecast(weekly_sales):
    assert train(weekly_sales).for_store("str_nope", 30) is None
