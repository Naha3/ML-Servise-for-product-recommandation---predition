# ML service

**Chalane aur samajhne ki mukammal guide: [GUIDE.md](GUIDE.md)** (Roman Urdu).

Two models for the platform, served over HTTP on port **8001**:

| Model | What it does | Used by |
|---|---|---|
| **Customer recommender** (M1) | Hybrid of item-item collaborative filtering, category affinity and recent popularity, time-decayed. Unknown users fall back to popularity. | Storefront "You might like" (`GET /recommendations/me`) and the product page "You might also like" (`GET /recommendations/similar/{id}`) |
| **Demand forecaster** (M2) | One global LightGBM model for every (store, product), direct 30-day horizon, Tweedie loss + 10%/90% quantile bands, Ramzan/Eid/Diwali/Christmas/11.11 calendar features. | Store owners' **Restock forecast** page (`GET /stores/{id}/forecast`): coverage, risk and reorder quantity |

Both are trained **from the live database** (through core-api's `/internal/ml/*` exports), in a background
thread at start-up, then every 6 hours, or on demand (`POST /retrain`, or the **Retrain now** button on the
admin *Recommendations* page).

```
 browser ─► Next.js ─► core-api (:8000) ──► ml-service (:8001)
                           ▲   │  GET /recommendations/{user}   best-effort, 1 s timeout,
                           │   │  GET /similar/{product}        falls back to rule-based
                           │   │  GET /forecast/{store}
                           │   └─ GET /status, POST /retrain    (Main Admin)
                           └──── GET /api/v1/internal/ml/{interactions,sales-daily}   (training data)
```

## Branches & CI/CD

Same pipeline as the backend and the frontend.

```
working branch ──(your PR)──▶ dev ──▶ qa ──▶ staging ──▶ production ──(your PR)──▶ main
                                     └──────── automatic ───────┘              (LIVE on Azure)
```

| Branch       | How code gets there                                          |
| ------------ | ------------------------------------------------------------ |
| working      | You push; **nothing runs**                                   |
| `dev`        | Your pull request; merge when `CI passed` is green           |
| `qa`         | Automatic, after `dev` passes                                |
| `staging`    | Automatic, after `qa` passes                                 |
| `production` | Automatic, after `staging` passes                            |
| `main`       | Your pull request `production` → `main`; merging it deploys  |

- [ci.yml](.github/workflows/ci.yml): lint, tests and, on pull requests, a check that the Docker
  image builds and starts.
- [deploy.yml](.github/workflows/deploy.yml): runs on `main`: the checks, then builds the image
  ([deployment/ml.Dockerfile](deployment/ml.Dockerfile)), starts it once, publishes it as
  `ghcr.io/naha3/shopiq-ml:<commit>` and deploys that image to the Azure web app `shopiq-ml`.
- [promote.yml](.github/workflows/promote.yml): runs when `dev` changes and carries that commit to
  `qa`, `staging` and `production`, testing at every step (Actions → **Promote**).

Do not open a pull request into `main` from `dev` or a working branch, or `qa` and `staging` are
skipped.

One-time setup on GitHub: Settings → Actions → General → "Read and write permissions", and these
repository secrets:

| Secret                         | What it is |
| ------------------------------ | ---------- |
| `PROMOTE_TOKEN`                | Fine-grained access token for this repo: **Contents** and **Workflows**, read and write |
| `AZURE_WEBAPP_PUBLISH_PROFILE` | The publish profile downloaded from the web app's Overview page in Azure |

Move the Azure web app to containers once, in this order (until then `deploy.yml` publishes the
image but does not touch the live service):

1. Merge to `main` once, so the image exists. Then on GitHub → Packages → `shopiq-ml` → Package
   settings, make it public, or give Azure a token with `read:packages`.
2. Point the web app at the image and its port:
   ```
   az webapp config container set -n shopiq-ml -g <group> --container-image-name ghcr.io/naha3/shopiq-ml:latest --docker-registry-server-url https://ghcr.io
   az webapp config appsettings set -n shopiq-ml -g <group> --settings WEBSITES_PORT=8000
   ```
3. When `/health` answers, set the repository **variable** `AZURE_CONTAINER_READY` to `true` and run
   Actions → **Deploy** on `main`.

## Run

```powershell
cd ml-service
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env      # then set INTERNAL_API_KEY = the same value as core-api's INTERNAL_API_KEY
.venv\Scripts\python -m uvicorn app.main:app --port 8001
```

core-api must be running first (the service pulls its training data from it). Training takes ~1 minute;
`GET /health` shows `ready.recommender` / `ready.forecaster` turning `true`. Until then the storefront keeps
using rule-based recommendations, and the forecast page says it is not available yet.

Environment (`.env`): `BACKEND_URL` (default `http://localhost:8000/api/v1`), `INTERNAL_API_KEY`
(shared secret, sent as `X-Internal-Key` in both directions), `RETRAIN_EVERY_HOURS` (default 6, `0` = never).

## Endpoints (all but `/health` need `X-Internal-Key`)

| | |
|---|---|
| `GET /health` | liveness + which models are ready |
| `GET /recommendations/{user_id}?limit=10` | `{product_ids, items:[{product_id, score, reason}], known_user}` |
| `GET /similar/{product_id}?limit=4` | `{product_ids, items}` |
| `GET /forecast/{store_id}?days=30` | per product: daily `yhat/lower/upper`, last-30-days history, `total`, `sigma` |
| `GET /status` | model registry + evaluation metrics |
| `POST /retrain` | start a background retrain |

core-api turns a forecast into the numbers a store owner sees:
`coverage = stock / forecast`, risk **HIGH** < 0.7 ≤ **MEDIUM** ≤ 1.0 < **LOW**,
`reorder = max(0, forecast + 1.65·σ − stock)`.

## Folder layout (all ML work lives here)

```
ml-service/
├─ app/                 the running service: recommender, forecaster, API
├─ tests/               its tests
├─ scripts/             evaluate_recommender.py
├─ data/                datasets (git-ignored) and the scripts that make them
│  ├─ processed/        events, users, products, daily sales, training workbooks
│  ├─ raw/              downloaded public datasets (RetailRocket, Online Retail II, Olist)
│  └─ seed/             generate_ml_training_data.py (the numbered files are placeholders)
├─ experiments/
│  └─ demand-prediction/   the earlier forecasting prototype and its synthetic CSVs
├─ docs/                ML design, evaluation results, diagrams (the .png files are still empty)
├─ deployment/          ml.Dockerfile (production image) and ml.env.example (placeholder)
└─ .github/             ml-ci.yml and the ML experiment issue template (placeholders)
```

The service itself does not read `data/` or `experiments/`: it trains from the live database through
core-api. To rebuild the datasets: `python data/seed/generate_ml_training_data.py`.
To run the prototype, change into `experiments/demand-prediction` first (its scripts use relative paths).

## Evaluation (numbers for the report)

Everything is a **time-based** split, never random.

```powershell
.venv\Scripts\python scripts\evaluate_recommender.py --source events --tune   # data/processed/events CSV (in this folder)
.venv\Scripts\python scripts\evaluate_recommender.py --source live            # purchases in the running core-api
```

Recommender, last 60 days held out, top-10, users with history:

| Dataset | Popularity nDCG@10 | Hybrid (tuned) nDCG@10 | Hit-rate@10 pop → hybrid |
|---|---|---|---|
| Events CSV (2,000 users, 80 products, behaviour with real taste) | 0.118 | **0.271** (2.3×) | 0.308 → **0.567** |
| Live demo orders (300 users, 24 products) | 0.498 | 0.498 (picks pure popularity) | 0.970 → 0.970 |

Why the second row ties: the seeded demo orders were generated from daily sales totals and assigned to customers
at random, so **there is no individual taste to learn** — the tuner (validation window before the test window)
correctly puts all weight on popularity instead of adding noise. With real shoppers' behaviour the personalised
parts get weight automatically on the next retrain.

Forecaster backtest (train on everything but the last 90 days, score those 90): WAPE **0.548** vs 0.565
(28-day moving average) vs 0.735 (same day last year); average error 25% below the last-year baseline;
the 10–90% band contains ~74% of real days. (`experiments/demand-prediction` reports WAPE 0.356 on its cleaner
CSV, which also filters stock-out and anomaly days — the live orders have neither flag.)

## Limits you should know about

* **Orders only.** The shop does not yet record views, clicks, searches or cart events, so the recommender
  learns from purchases only. Adding event tracking (`user_events`, see `docs/10-ai-ml-roadmap.md`) is the
  biggest upgrade; `scripts/evaluate_recommender.py --source events` shows what it unlocks.
* **Forecast origin.** The model forecasts from the last day with *complete* data (a day counts once it has
  ≥ 25% of a normal day's sales), so a few stray test orders do not look like a demand collapse. With the
  demo data that is 2025-12-31, so the forecast covers Jan 2026.
* **Stock-outs are not modelled.** Days with zero sales because the shelf was empty look like zero demand.
* **Dense similarity matrix** (items × items): fine up to a few thousand products.
* In-memory models: a restart retrains (≈1 min). Persist to disk if that ever matters.

## Tests

```powershell
.venv\Scripts\python -m pytest tests
```
