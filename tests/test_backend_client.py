"""What core-api actually sends has to be readable."""

import httpx

from app import backend_client


def test_timestamps_with_and_without_microseconds_in_one_file(monkeypatch):
    csv = (
        "user_id,product_id,category_id,store_id,quantity,unit_price,ts\n"
        "u1,p1,c1,s1,2,100,2022-01-01T14:29:00+00:00\n"  # seeded history
        "u2,p2,c1,s1,1,200,2026-12-02T08:49:51.065219+00:00\n"  # an order placed in the app
    )

    def fake_get(url, **_kwargs):
        return httpx.Response(200, text=csv, request=httpx.Request("GET", url))

    monkeypatch.setattr(backend_client.httpx, "get", fake_get)
    df = backend_client.fetch_interactions()

    assert list(df["ts"].dt.year) == [2022, 2026]
    assert df["ts"].dt.tz is None
    assert list(df["weight"]) == [2, 1]
