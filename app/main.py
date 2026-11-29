"""ML service for the e-commerce platform.

    GET  /health                          (public) liveness + which models are ready
    GET  /recommendations/{user_id}       customer "You might like"
    GET  /similar/{product_id}            "More like this"
    GET  /forecast/{store_id}?days=30     demand forecast for a store's products
    GET  /status                          model registry + evaluation metrics
    POST /retrain                         rebuild both models from the live database

Every endpoint except /health needs the `X-Internal-Key` header (INTERNAL_API_KEY). Models
train in a background thread at start-up and again every RETRAIN_EVERY_HOURS.
"""

import asyncio
import secrets
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query

from app import config
from app.state import ModelState

state = ModelState()


async def _scheduler() -> None:
    interval = config.RETRAIN_EVERY_HOURS * 3600
    while interval > 0:
        await asyncio.sleep(interval)
        state.start_background_training()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.start_background_training()
    task = asyncio.create_task(_scheduler())
    yield
    task.cancel()


app = FastAPI(title="ShopIQ ML service", lifespan=lifespan)


def require_key(x_internal_key: Annotated[str | None, Header()] = None) -> None:
    if not x_internal_key or not secrets.compare_digest(
        x_internal_key.encode(), config.INTERNAL_API_KEY.encode()
    ):
        raise HTTPException(status_code=401, detail="Invalid internal key.")


Authed = Annotated[None, Depends(require_key)]


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "training": state.status["training"],
        "ready": {
            "recommender": state.recommender is not None,
            "forecaster": state.forecaster is not None,
        },
        "last_error": state.status["last_error"],
    }


@app.get("/recommendations/{user_id}")
def recommendations(user_id: str, _k: Authed, limit: int = Query(default=10, ge=1, le=50)) -> dict:
    model = state.recommender
    if model is None:
        raise HTTPException(status_code=503, detail="The recommender is still training.")
    recs = model.recommend(user_id, limit)
    return {
        "product_ids": [r.product_id for r in recs],
        "items": [
            {"product_id": r.product_id, "score": round(r.score, 4), "reason": r.reason} for r in recs
        ],
        "known_user": user_id in model.user_idx,
    }


@app.get("/similar/{product_id}")
def similar(product_id: str, _k: Authed, limit: int = Query(default=4, ge=1, le=20)) -> dict:
    model = state.recommender
    if model is None:
        raise HTTPException(status_code=503, detail="The recommender is still training.")
    recs = model.similar(product_id, limit)
    return {
        "product_ids": [r.product_id for r in recs],
        "items": [{"product_id": r.product_id, "score": round(r.score, 4)} for r in recs],
    }


@app.get("/forecast/{store_id}")
def forecast(store_id: str, _k: Authed, days: int = Query(default=30, ge=7, le=30)) -> dict:
    model = state.forecaster
    if model is None:
        raise HTTPException(status_code=503, detail="The forecaster is still training.")
    result = model.for_store(store_id, days)
    if result is None:
        raise HTTPException(status_code=404, detail="No sales history for this store yet.")
    return result


@app.get("/status")
def status(_k: Authed) -> dict:
    return state.status


@app.post("/retrain")
def retrain(_k: Authed) -> dict:
    started = state.start_background_training()
    return {"started": started, "training": state.status["training"]}
