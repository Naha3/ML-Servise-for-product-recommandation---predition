# ShopIQ ML Service — Mukammal Working Guide

Yeh guide batati hai ke `ml-service` kya karti hai, aap ke customers aur stores ko kya milta hai, isay kaise chalayein, aur masla aaye to kya karein.
Neeche ke commands aur messages **26 Nov 2026** ko temporary SQLite database par dono services chala kar check kiye gaye. Production (Render) par `ml-service` abhi deploy aur test **nahi** hui.

---

## 1. Ek nazar mein

| Model | Kya karta hai | Kis ke liye |
|---|---|---|
| **M1: Recommender** | Har customer ko products suggest karta hai, aur "is jaisa aur" dikhata hai | Customers |
| **M2: Demand forecaster** | Agle 30 din mein har product kitna bikega, aur kitna reorder karna hai | Store owners / staff |

`ml-service` alag FastAPI program hai (port **8001**). Browser is se seedha baat **nahi** karta; sirf backend (`core-api`) karta hai.

```
Browser ──► Frontend (Next.js :3000) ──► core-api (:8000) ──► ml-service (:8001)
                                            ▲                      │
                                            └── sales data (CSV) ──┘
                                                /internal/ml/*  (X-Internal-Key)
```

1. `ml-service` start hote hi core-api se orders ka data CSV mein mangti hai.
2. Dono models train karti hai (memory mein rehte hain, disk par save nahi hote).
3. Har **6 ghante** baad dobara train karti hai (`RETRAIN_EVERY_HOURS`), ya jab aap "Retrain now" dabayein.
4. core-api jab chahe recommendations ya forecast mangta hai.

Restart karne par models dobara train hote hain. Training ke dauran ML ke jawab `503 still training` aate hain.

---

## 2. Kis ko kya result milta hai

### 2.1 Customer

| Jagah | Kya dikhta hai |
|---|---|
| Home page `/` → **You might like** | Us customer ke liye suggestions |
| Home page → **Most popular** | Sab se zyada bikne wale (guest ko bhi). Yeh core-api khud nikalta hai, ML ke baghair bhi chalta hai |
| Product page `/p/...` → related products | Is product ke saath jo log aur kharidte hain |

**Score kaise banta hai:** teen cheezein mila kar, aur inka wazan har training par khud tune hota hai:
- **Milte julte khareedar** (item-item collaborative filtering)
- **Pasandeeda category** (customer kis category se zyada leta hai)
- **Haal ki popularity** (pichle 90 din)

Purani khareed ka asar waqt ke saath kam hota hai (120 din mein aadha). Jo cheez pichle 14 din mein li ho, wo thori neeche chali jati hai.
**Sirf khareed (orders)** dekhi jati hai. Views, clicks aur search abhi record nahi hote. Cancel aur refund wale orders gine nahi jate.

**ML band ho to bhi site chalti hai.** Response mein `strategy` batata hai kaun sa tareeqa chala:

| strategy | Matlab |
|---|---|
| `ml` | ML model ka jawab |
| `personalized` | ML nahi mila: customer ki history se simple rules |
| `popular` | Guest ya naya customer: best sellers |
| `category` | Product page: usi category ke products |

### 2.2 Store owner / staff: **Restock forecast** (`/admin/forecast`)

| Column | Matlab |
|---|---|
| In stock | Abhi available stock |
| Agle 30 din ki demand | Model ka andaza |
| Coverage | `stock ÷ 30 din ki demand` |
| Risk | **HIGH** < 0.7 ≤ **MEDIUM** ≤ 1.0 < **LOW** |
| Reorder | `max(0, demand + 1.65 × uncertainty − stock)` (taqreeban 95% service level) |

Test run se asli misaal:

| Product | Stock | Agle 30 din | Coverage | Risk | Reorder |
|---|---|---|---|---|---|
| Cooking Oil | 5 | 36.1 | 0.14 | HIGH | 42 |
| Rice 5kg | 40 | 36.5 | 1.09 | LOW | 8 |

Matlab: Cooking Oil khatam hone wala hai, 42 aur mangwayein.

**Kaun dekh sakta hai:**
- Store owner, ya staff jise reports dekhne ki permission ho.
- Store ka plan **Silver, Gold ya Diamond** ho. Free plan par page locked hota hai. Jis store ka koi subscription record hi na ho, use sab features milte hain.
- Main Admin hamesha dekh sakta hai.
- Customer ko yeh page nahi milta (API `403` deti hai).

Jis product ki kabhi sale nahi hui, us ka forecast nahi banta.

Forecaster **LightGBM** model hai: pichli sales, hafte ka din, mahina, aur Ramzan, Eid, Diwali, Christmas, Black Friday, 11.11 jaise events dekhta hai.

### 2.3 Main Admin: **Recommendations** (`/admin/ml`)
- Dono models kab train hue, kitne data par, aur accuracy ke numbers.
- **Retrain now** button.

**Accuracy numbers samajhna:**
- **nDCG@10 / hit-rate** (recommender): zyada behtar.
- **WAPE** (forecast ki ghalti): **kam** behtar. `wape_naive_364` ("pichle saal jaisa" andaza) se kam ho to model faida de raha hai.
- Report ke liye numbers `docs/07-evaluation-results.md` mein hain. Chhote ya random demo data ke numbers report mein na likhein.

---

## 3. Kitna data chahiye (naapa hua)

5 products aur taqreeban 6 order lines rozana ke data par asli training code chala kar:

| Order history | Recommender | Forecaster |
|---|---|---|
| 14 se 110 din | ❌ | ❌ |
| 121 / 125 din | ✅ | ✅ (accuracy numbers nahi) |
| 135, 150 din | ✅ | ❌ |
| **170 din ya zyada** | ✅ | ✅ (accuracy numbers ke saath) |

**Salah: kam az kam 6 mahine ke orders.** Zyada products ya kam sales ho to had thori mukhtalif ho sakti hai.

> **Do maloom bugs (abhi theek nahi hue):**
> 1. **120 din se kam history** par recommender crash hota hai (`No interactions to train on.`), aur us ke baad forecaster chalta hi nahi. Forecaster akela 70 din (5 products) par train ho sakta tha.
> 2. Taqreeban **130–160 din** par forecaster accuracy test ke chakkar mein fail ho jata hai (`Not enough history to train the forecaster.`).
>
> Tab tak site rules-based recommendations dikhati rehti hai, aur forecast page "not available" kehta hai.

Naya database (aap ka production abhi) → `The database has no purchases yet.` Yeh error nahi, bas data ka intezar hai.

---

## 4. Apne computer par chalana

### 4.1 Pehli baar

```powershell
cd D:\Naha\AI_fyp\ml-service
python -m venv .venv                              # agar .venv pehle se nahi
.\.venv\Scripts\pip install -r requirements.txt   # Python 3.12
copy .env.example .env                            # agar .env pehle se nahi
```

`ml-service\.env`:

| Variable | Matlab |
|---|---|
| `BACKEND_URL` | `http://localhost:8000/api/v1` (aakhir mein `/api/v1` zaroori) |
| `INTERNAL_API_KEY` | **Bilkul wahi** jo backend ki env file mein hai |
| `RETRAIN_EVERY_HOURS` | `6` (`0` = sirf start par aur button se) |

### 4.2 Pehle tay karein: backend kis database par?

Aap ka `config.py` ab default **prod** hai. Do raaste:

**A. Local database (testing ke liye, tajweez shuda)**
Backend terminal mein `$env:APP_ENV="local"`. `.env.local` pehle se `http://localhost:8001` par set hai aur key `ml-service\.env` se match karti hai. Local PostgreSQL chalu aur migrated hona chahiye (`python -m alembic upgrade head`).

**B. Production database (Supabase)**
Abhi **juda hua nahi** hai. Yeh karein:
1. `backend\.env.prod` mein `ML_SERVICE_URL=http://localhost:8001`
2. `.env.prod` ki `INTERNAL_API_KEY` ko `ml-service\.env` mein copy karein
3. Dono restart karein

(Raaste B se A par wapas aayein to key bhi wapas milani hogi.)

### 4.3 Roz start karna (3 terminals)

```powershell
# Terminal 1: backend
cd D:\Naha\AI_fyp\backend-AI-Powered-E-Commerce-Recommendation-Demand-Prediction-System
.\myenv\Scripts\Activate.ps1
$env:APP_ENV="local"          # sirf raasta A ke liye
python -m uvicorn app.main:app --port 8000

# Terminal 2: ML service (backend ke BAAD)
cd D:\Naha\AI_fyp\ml-service
.\.venv\Scripts\python -m uvicorn app.main:app --port 8001

# Terminal 3: frontend
cd D:\Naha\AI_fyp\frontend-AI-Powered-E-Commerce-Recommendation-Demand-Prediction-System
pnpm dev
```

Backend pehle chalayein. Agar ML pehle chal gayi to training fail hogi; "Retrain now" dabayein ya ML restart karein.

### 4.4 Check karein

```powershell
cd D:\Naha\AI_fyp\ml-service
curl.exe http://localhost:8001/health
```
Sab theek ho to:
```json
{"status":"ok","training":false,"ready":{"recommender":true,"forecaster":true},"last_error":null}
```
`ready` mein `false` ho to `last_error` parhein (section 7).

Key wale endpoints (key screen par nahi aati):
```powershell
$key = (Select-String '^INTERNAL_API_KEY=' .env).Line.Split('=',2)[1]
curl.exe -H "X-Internal-Key: $key" http://localhost:8001/status
curl.exe -X POST -H "X-Internal-Key: $key" http://localhost:8001/retrain
```

| Endpoint | Kaam |
|---|---|
| `GET /health` | Zinda hai, aur kaun sa model taiyar (key nahi chahiye) |
| `GET /recommendations/{user_id}?limit=10` | Customer ke liye |
| `GET /similar/{product_id}?limit=4` | Product jaisa aur |
| `GET /forecast/{store_id}?days=30` | Store ka forecast (7–30 din) |
| `GET /status` | Training aur accuracy |
| `POST /retrain` | Dobara train |

Phir site par: login → home page (**You might like**), `/admin/forecast`, `/admin/ml`.

---

## 5. Apne stores aur customers ke liye results lana

1. Main Admin banayein: backend folder mein `python -m scripts.make_admin --create aap@email.com`
2. Categories, stores, products aur **stock** add karein. Stock ke baghair product recommendations mein nahi aata aur reorder ka hisaab ghalat hota hai.
3. Store ka plan Silver ya us se upar rakhein.
4. Customers register karein aur orders aayen. **Lagbhag 6 mahine** ki history ke baad dono models poori tarah chalte hain.
5. `/admin/ml` se **Retrain now**, ya 6 ghante intezar.

Naye orders ka asar agle retrain ke baad nazar aata hai, foran nahi. Training adhoore aakhri dinon ko chhor deti hai (jis din ki sales median ke 25% se kam hon).

**Demo ke liye purana data chahiye?**
- ⚠️ `backend\scripts\seed_synthetic_demo.py` **mat chalayein jab tak database khali ya sirf testing ka na ho.** Yeh **sab** orders, cart items, products, categories aur stores **delete** karti hai, baghair poochhe. Is mein database ki koi hifazati check nahi, aur aap ka default database **production** hai.
- `data\` aur `experiments\` ki CSV files service **khud nahi** parhti; woh offline jaanch aur report ke liye hain:
  ```powershell
  .\.venv\Scripts\python scripts\evaluate_recommender.py --source events --tune
  .\.venv\Scripts\python data\seed\generate_ml_training_data.py     # datasets dobara banana (purani files overwrite)
  ```

---

## 6. Production (Render)

> Yeh steps abhi Render par aazmaye **nahi** gaye.

**Pehle backend update karein.** 26 Nov ko `https://backend-ai-powered-e-commerce.onrender.com/api/v1/internal/ml/products` **404** deta tha, yani deployed code purana hai.

1. `ml-service` ko git repo banayein aur GitHub par push karein (`.env` aur datasets `.gitignore` mein hain).
2. Render → New → **Web Service**:

| Setting | Value |
|---|---|
| Runtime | Python |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Health check path | `/health` |

3. ML service ke env vars:

| Variable | Value |
|---|---|
| `PYTHON_VERSION` | `3.12.10` |
| `BACKEND_URL` | `https://backend-ai-powered-e-commerce.onrender.com/api/v1` |
| `INTERNAL_API_KEY` | Backend wali key (kam az kam 16 characters) |
| `RETRAIN_EVERY_HOURS` | `6` |

4. **Backend** ke env vars mein: `ML_SERVICE_URL=https://<aap-ki-ml-service>.onrender.com`, aur wahi `INTERNAL_API_KEY`.
5. Check: `https://<ml>.onrender.com/health`, phir `/admin/ml`.

Dhyan rakhein:
- **Free plan** idle hone par so jata hai. Storefront ML ka sirf **1 second** intezar karta hai, phir rules-based dikhata hai aur 30 second tak ML ko chhor deta hai. Demo se pehle `/health` khol kar service jagayein. Har jaagne par training dobara hoti hai.
- **Ek hi instance** rakhein: models memory mein hain.
- Agar `libgomp.so.1 not found` aaye (LightGBM ki library), to Docker image banani hogi. `deployment/ml.Dockerfile` abhi khali placeholder hai.
- Key ke baghair har endpoint `401` deta hai (sirf `/health` khula hai). Phir bhi key mazboot rakhein.

---

## 7. Masle aur hal

| Nazar aata hai | Wajah | Hal |
|---|---|---|
| `last_error: ... The database has no purchases yet.` | Koi order nahi | Orders aane dein, phir retrain |
| `No interactions to train on.` | History 120 din se kam (bug 1) | Zyada history, ya bug fix |
| `Not enough history to train the forecaster.` | Kam history, ya 130–160 din (bug 2) | 170+ din |
| `last_error` mein `403` | `INTERNAL_API_KEY` match nahi | Dono jagah ek jaisi, restart |
| `last_error` mein `404` | Backend purana, ya `BACKEND_URL` ghalat | Backend update; URL `/api/v1` par khatam ho |
| `ConnectError` | Backend band | Backend chalayein, retrain |
| Forecast page: "ML service is not reachable" | ML band, ya backend ka `ML_SERVICE_URL` ghalat | ML chalayein / URL theek karein |
| "models are still training" | Training jari | Ek do minute baad |
| "No sales history for this store yet" | Is store ki sale nahi | Orders ke baad retrain |
| Forecast page locked | Free plan | Plan upgrade |
| `strategy` `ml` ke bajaye `personalized` | ML band, slow, ya abhi train nahi | `/health` dekhein |

---

## 8. Jo abhi nahi hai

- Views, clicks, search aur cart events record nahi hote, to recommendations sirf khareed se seekhti hain. Yeh sab se bada agla izafa ho sakta hai.
- Models disk par save nahi hote.
- Upar likhe do training bugs.
- `deployment/`, `.github/` ki files aur diagrams abhi khali placeholders hain.

Mazeed tafseel: [README.md](README.md), [docs/06-ml-design.md](docs/06-ml-design.md), [docs/07-evaluation-results.md](docs/07-evaluation-results.md).
