import pytest
from fastapi.testclient import TestClient

from app import config
from app.forecaster import train as train_forecaster
from app.main import app, state
from app.recommender import HybridRecommender

KEY = {"X-Internal-Key": config.INTERNAL_API_KEY}


@pytest.fixture
def client(monkeypatch):
    # no real backend / background training in unit tests
    monkeypatch.setattr(state, "start_background_training", lambda: False)
    state.recommender = None
    state.forecaster = None
    with TestClient(app) as c:
        yield c
    state.recommender = None
    state.forecaster = None


def test_health_is_public_and_reports_readiness(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["ready"] == {"recommender": False, "forecaster": False}


def test_other_endpoints_require_the_internal_key(client):
    assert client.get("/recommendations/u1").status_code == 401
    assert client.get("/forecast/s1", headers={"X-Internal-Key": "wrong"}).status_code == 401
    assert client.get("/status").status_code == 401


def test_503_while_models_are_still_training(client):
    assert client.get("/recommendations/u1", headers=KEY).status_code == 503
    assert client.get("/forecast/s1", headers=KEY).status_code == 503


def test_recommendation_endpoint_contract(client, clustered_interactions):
    state.recommender = HybridRecommender().fit(clustered_interactions)
    body = client.get("/recommendations/A1?limit=4", headers=KEY).json()
    assert len(body["product_ids"]) == 4
    assert body["known_user"] is True
    assert {"product_id", "score", "reason"} <= set(body["items"][0])
    assert client.get("/recommendations/stranger", headers=KEY).json()["known_user"] is False
    similar = client.get("/similar/a1?limit=2", headers=KEY).json()
    assert len(similar["product_ids"]) == 2


def test_forecast_endpoint_contract_and_404(client, weekly_sales):
    state.forecaster = train_forecaster(weekly_sales)
    ok = client.get("/forecast/str_1?days=14", headers=KEY).json()
    assert ok["horizon_days"] == 14
    assert len(ok["products"]["p_fan"]["daily"]) == 14
    assert client.get("/forecast/nope", headers=KEY).status_code == 404
