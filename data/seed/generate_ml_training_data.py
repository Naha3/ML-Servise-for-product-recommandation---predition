#!/usr/bin/env python3
"""Generate a complete synthetic ML training dataset in the ml_training_data_reference.xlsx schema.

Outputs (data/processed/):
  sales/forecasting_daily.csv         M2 demand forecasting  (store x product x day)
  events/recommendation_events.csv    M1 recommendation      (user/session/product events)
  products/products.csv               product catalog
  events/users.csv                    pseudonymous user table
  ml_training_data_full.xlsx          all of the above + README sheet in one workbook

Pure standard library (no pandas/numpy needed).  Deterministic: python generate_ml_training_data.py [seed]
Calendar assumes a Pakistan market (Ramzan, Eid, 14 Aug, ...).  Islamic dates are approximate.
"""
import bisect
import csv
import math
import random
import sys
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from xml.sax.saxutils import escape

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
START, END = date(2024, 9, 1), date(2026, 8, 31)
N_DAYS = (END - START).days + 1
DAYS = [START + timedelta(i) for i in range(N_DAYS)]
OUT = Path(__file__).resolve().parents[1] / "processed"

STORES = ["store_001", "store_002", "store_003"]
STORE_MULT = {"store_001": 1.0, "store_002": 0.65, "store_003": 0.45}
STORE_TILT = {"store_001": {}, "store_002": {"fashion": 1.2}, "store_003": {"electronics": 1.25, "books": 1.1}}
STORE_GROWTH = 0.30  # +30% traffic over the window
N_USERS, N_ANON = 2000, 5000
DEVICES, DEV_W = ["mobile", "desktop", "tablet"], [62, 28, 10]

# ----------------------------------------------------------------------------- calendar
def _d(y, m, dd):
    return date(y, m, dd)


RAMZAN = [(_d(2025, 3, 2), _d(2025, 3, 30)), (_d(2026, 2, 19), _d(2026, 3, 20))]
EID_FITR = [(_d(2025, 3, 31), _d(2025, 4, 2)), (_d(2026, 3, 21), _d(2026, 3, 23))]
EID_ADHA = [(_d(2025, 6, 7), _d(2025, 6, 9)), (_d(2026, 5, 28), _d(2026, 5, 30))]
FIXED_HOL = {(2, 5), (3, 23), (5, 1), (8, 14), (11, 9), (12, 25)}
OTHER_HOL = {_d(2024, 9, 16), _d(2025, 9, 6), _d(2026, 8, 26), _d(2025, 7, 5), _d(2025, 7, 6),
             _d(2026, 6, 25), _d(2026, 6, 26)}


def _in(day, ranges):
    return any(a <= day <= b for a, b in ranges)


def _pre(day, ranges, span):
    """0..1 ramp that grows as the festival approaches (span days before first day)."""
    for a, _ in ranges:
        delta = (a - day).days
        if 1 <= delta <= span:
            return 1 - (delta - 1) / span
    return 0.0


def _black_friday(year):
    x = _d(year, 11, 30)
    while x.weekday() != 4:
        x -= timedelta(1)
    return x


def build_calendar():
    cal = []
    for day in DAYS:
        eid_day = _in(day, EID_FITR) or _in(day, EID_ADHA)
        holiday = eid_day or (day.month, day.day) in FIXED_HOL or day in OTHER_HOL
        bf = _black_friday(day.year)
        is_bf = -1 <= (day - bf).days <= 3
        fitr_pre, adha_pre = _pre(day, EID_FITR, 12), _pre(day, EID_ADHA, 7)
        sale = 0.0
        if day.month == 8 and 8 <= day.day <= 14:
            sale = 0.20
        elif day.month == 11 and 10 <= day.day <= 12:
            sale = 0.15
        elif is_bf:
            sale = 0.25
        elif any(0 < (a - day).days <= 5 for a, _ in EID_FITR):
            sale = 0.15
        elif any(0 <= (day - a).days <= 2 for a, _ in RAMZAN):
            sale = 0.10
        elif (day.month == 12 and day.day >= 26) or (day.month == 1 and day.day <= 2):
            sale = 0.10
        doy = day.timetuple().tm_yday
        infl = 1.0 if day < _d(2025, 1, 1) else (1.03 if day < _d(2026, 1, 1) else 1.03 * 1.04)
        cal.append(dict(
            dow=day.weekday(), weekend=int(day.weekday() >= 5), holiday=int(holiday), eid_day=eid_day,
            ramzan=_in(day, RAMZAN), fitr_pre=fitr_pre, adha_pre=adha_pre, sale=sale, bf=is_bf,
            school=(day.month == 8 and day.day >= 10) or (day.month == 9 and day.day <= 20),
            winter=1.1 + 0.8 * math.cos(2 * math.pi * (doy - 360) / 365),
            summer=1.1 + 0.8 * math.cos(2 * math.pi * (doy - 190) / 365), infl=infl))
    return cal


CAL = build_calendar()
DOW_MULT = [0.95, 0.90, 0.92, 1.00, 1.10, 1.25, 1.15]
_SEASON_CACHE = {}


def season_mult(cat, tags, i):
    key = (cat, tags, i)
    if key in _SEASON_CACHE:
        return _SEASON_CACHE[key]
    c, m = CAL[i], 1.0
    if c["ramzan"]:
        m += {"grocery": 0.5, "kitchen": 0.3, "sports": -0.3, "fashion": 0.15, "beauty": 0.1}.get(cat, 0)
        if "ramzan_food" in tags:
            m += 1.0
    m += c["fitr_pre"] * {"fashion": 1.0, "beauty": 0.7, "grocery": 0.3, "home": 0.3, "electronics": 0.25,
                          "kitchen": 0.25}.get(cat, 0.05)
    if "eid" in tags:
        m += c["fitr_pre"] * 1.0
    m += c["adha_pre"] * {"fashion": 0.3, "kitchen": 0.5, "grocery": 0.3}.get(cat, 0.05)
    if c["eid_day"]:
        m *= 0.6
    if "winter" in tags:
        m *= c["winter"]
    if "summer" in tags:
        m *= c["summer"]
    if c["school"]:
        m += 0.9 if "school" in tags else (0.25 if cat == "books" else 0)
    if c["sale"] > 0:
        m *= 1.1
    m = max(0.25, m)
    _SEASON_CACHE[key] = m
    return m


# ----------------------------------------------------------------------------- catalog
CATEGORIES = [  # (key, brands, products[(name, price, tags, search queries)])
    ("home", ["Northstar", "HomeCraft", "Nest&Co", "Urbano"], [
        ("Cushion Cover Set (4 pcs)", 19.99, (), ["cushion covers", "cushion cover set", "sofa cushions"]),
        ("LED Table Lamp", 24.99, (), ["table lamp", "led lamp", "study lamp"]),
        ("Cotton Bed Sheet Set", 39.99, (), ["bed sheet", "bedsheet set", "cotton bed sheet"]),
        ("Wall Clock Modern", 17.5, (), ["wall clock", "clock"]),
        ("Storage Basket", 14.99, (), ["storage basket", "basket organizer"]),
        ("Blackout Curtains (Pair)", 44.0, (), ["curtains", "blackout curtains"]),
        ("Door Mat Anti-Slip", 9.99, (), ["door mat", "doormat"]),
        ("Photo Frame Set", 12.99, (), ["photo frame", "frame set"]),
        ("Room Air Freshener", 6.99, (), ["air freshener", "room freshener"]),
        ("Laundry Hamper", 21.99, (), ["laundry basket", "laundry hamper"])]),
    ("kitchen", ["ChefLine", "KitchenPro", "Zaika", "Northstar"], [
        ("Non-Stick Frying Pan", 27.99, (), ["frying pan", "non stick pan", "fry pan"]),
        ("Electric Kettle 1.8L", 29.99, (), ["electric kettle", "kettle"]),
        ("Stainless Knife Set", 32.0, (), ["knife set", "kitchen knives"]),
        ("Coffee Grinder", 34.5, (), ["coffee grinder", "grinder", "kitchen coffee grinder"]),
        ("Lunch Box Set", 11.99, ("school",), ["lunch box", "tiffin box"]),
        ("Blender 600W", 49.99, (), ["blender", "juicer blender"]),
        ("Air Fryer 4L", 89.99, (), ["air fryer", "oil free fryer"]),
        ("Dinner Set 24 pcs", 59.99, (), ["dinner set", "crockery set"]),
        ("Steel Water Bottle", 13.99, ("summer",), ["water bottle", "steel bottle"]),
        ("Spice Rack Organizer", 18.99, (), ["spice rack", "masala rack"])]),
    ("fashion", ["Sitara", "UrbanLoom", "Kraft & Co", "Zenith"], [
        ("Denim Jeans", 34.99, (), ["jeans", "denim jeans", "mens jeans"]),
        ("Leather Wallet", 22.0, (), ["wallet", "leather wallet"]),
        ("Casual Sneakers", 54.99, (), ["sneakers", "casual shoes"]),
        ("Winter Jacket", 79.99, ("winter",), ["winter jacket", "jacket", "puffer jacket"]),
        ("Cotton Kurta", 28.0, ("eid",), ["kurta", "cotton kurta", "mens kurta"]),
        ("Lawn Suit 3-Piece", 45.0, ("summer", "eid"), ["lawn suit", "lawn 3 piece", "summer lawn"]),
        ("UV Sunglasses", 19.99, ("summer",), ["sunglasses", "uv sunglasses"]),
        ("Wool Shawl", 32.0, ("winter",), ["shawl", "wool shawl", "winter shawl"]),
        ("School Backpack", 36.5, ("school",), ["backpack", "school bag"]),
        ("Classic Wrist Watch", 64.0, (), ["wrist watch", "mens watch"])]),
    ("books", ["PageTurner", "Ilm Publications", "Bright Minds", "Qalam House"], [
        ("Python Programming Guide", 29.99, (), ["python book", "programming book"]),
        ("Kids Story Collection", 15.99, (), ["kids stories", "story books"]),
        ("Self-Help Bestseller", 14.5, (), ["self help book", "motivational book"]),
        ("Urdu Poetry Anthology", 9.99, (), ["urdu poetry", "shayari book"]),
        ("Exam Prep Guide", 18.0, ("school",), ["exam prep", "past papers"]),
        ("Desi Recipes Cookbook", 21.0, ("ramzan_food",), ["cookbook", "recipe book"]),
        ("Notebook Pack (5)", 7.99, ("school",), ["notebook", "copy pack"]),
        ("History of the Subcontinent", 19.5, (), ["history book", "subcontinent history"]),
        ("Comic Collection", 11.5, (), ["comics", "comic book"]),
        ("Bestselling Novel", 12.99, (), ["novel", "bestseller novel"])]),
    ("electronics", ["VoltEdge", "Sonique", "TechNova", "Pixelon"], [
        ("Wireless Earbuds", 39.99, (), ["earbuds", "wireless earbuds", "bluetooth earphones"]),
        ("Power Bank 20000mAh", 24.99, (), ["power bank", "20000mah power bank"]),
        ("Smart Watch", 59.99, (), ["smart watch", "fitness watch"]),
        ("Bluetooth Speaker", 44.99, (), ["bluetooth speaker", "portable speaker"]),
        ("Phone Case", 8.99, (), ["phone case", "mobile cover"]),
        ("USB-C Cable", 6.99, (), ["usb c cable", "type c cable"]),
        ("HD Webcam", 42.0, (), ["webcam", "hd webcam"]),
        ("Mechanical Keyboard", 69.0, (), ["mechanical keyboard", "gaming keyboard"]),
        ("Wireless Mouse", 18.99, (), ["wireless mouse", "mouse"]),
        ("Smart LED Bulb", 12.5, (), ["smart bulb", "led bulb"])]),
    ("beauty", ["GlowLab", "Noor Care", "PureLeaf", "Aura"], [
        ("Face Wash", 8.99, (), ["face wash", "facewash"]),
        ("Moisturizer Cream", 14.99, (), ["moisturizer", "face cream"]),
        ("Perfume 50ml", 49.0, ("eid",), ["perfume", "mens perfume", "fragrance"]),
        ("Matte Lipstick", 11.99, (), ["lipstick", "matte lipstick"]),
        ("Hair Oil", 7.5, (), ["hair oil", "coconut hair oil"]),
        ("Sunscreen SPF50", 12.99, ("summer",), ["sunscreen", "spf 50"]),
        ("Shampoo", 9.99, (), ["shampoo", "anti dandruff shampoo"]),
        ("Beard Trimmer", 26.99, (), ["beard trimmer", "trimmer"]),
        ("Henna Cone Pack", 3.99, ("eid",), ["mehndi", "henna cone"]),
        ("Makeup Kit", 39.0, ("eid",), ["makeup kit", "makeup set"])]),
    ("sports", ["ProFit", "Kickstart", "Champion Gear", "ActiveX"], [
        ("Yoga Mat", 19.99, (), ["yoga mat", "exercise mat"]),
        ("Dumbbell Set", 44.99, (), ["dumbbells", "dumbbell set"]),
        ("Cricket Bat", 59.0, (), ["cricket bat", "tape ball bat"]),
        ("Football", 17.99, (), ["football", "soccer ball"]),
        ("Running Shoes", 62.0, (), ["running shoes", "sports shoes"]),
        ("Skipping Rope", 6.99, (), ["skipping rope", "jump rope"]),
        ("Badminton Racket Set", 27.5, (), ["badminton racket", "badminton set"]),
        ("Gym Gloves", 12.99, (), ["gym gloves", "workout gloves"]),
        ("Sports Water Jug", 15.0, ("summer",), ["water jug", "sports bottle"]),
        ("Resistance Bands", 14.5, (), ["resistance bands", "exercise bands"])]),
    ("grocery", ["FarmFresh", "Desi Harvest", "GoldenGrain", "NutriBite"], [
        ("Basmati Rice 5kg", 12.99, (), ["basmati rice", "rice 5kg"]),
        ("Extra Virgin Olive Oil", 9.99, (), ["olive oil", "extra virgin olive oil"]),
        ("Ajwa Dates 500g", 15.5, ("ramzan_food",), ["dates", "ajwa dates", "khajoor"]),
        ("Green Tea", 6.5, (), ["green tea", "tea bags"]),
        ("Pure Honey", 11.99, (), ["honey", "pure honey"]),
        ("Dry Fruits Box", 24.99, ("ramzan_food", "eid"), ["dry fruits", "dry fruit box"]),
        ("Masala Spice Set", 13.5, (), ["masala", "spice set"]),
        ("Pasta Pack", 3.49, (), ["pasta", "macaroni"]),
        ("Instant Coffee", 7.99, (), ["instant coffee", "coffee jar"]),
        ("Desi Ghee 1kg", 14.0, (), ["desi ghee", "ghee"])]),
]
RELATED_PAIRS = [(204, 809), (206, 807), (501, 505), (503, 708), (310, 303), (305, 306), (306, 609), (303, 705),
                 (309, 405), (309, 407), (603, 604), (803, 806), (701, 710), (101, 106), (504, 501), (208, 210)]


def build_products(rng):
    prods = []
    for ci, (key, brands, items) in enumerate(CATEGORIES, 1):
        for ni, (name, price, tags, queries) in enumerate(items, 1):
            prods.append(dict(
                id=f"prod_{ci}{ni:02d}", cat=f"cat_{key}", key=key, name=name, brand=brands[(ni - 1) % 4],
                price=price, band="low" if price < 20 else ("mid" if price < 45 else "high"),
                tags=tags, queries=queries))
    # popularity ranks: Zipf, cheaper items slightly more popular
    order = sorted(range(len(prods)), key=lambda i: math.log(prods[i]["price"]) * 0.3 + rng.gauss(0, 1))
    for rank, i in enumerate(order, 1):
        prods[i]["base"] = 38 / rank ** 0.65
    late = rng.sample([i for i in order[8:]], 10)  # products launched inside the window
    for i, p in enumerate(prods):
        p["launch"] = START + timedelta(rng.randint(60, 520)) if i in late else START - timedelta(rng.randint(45, 900))
        p["slope"] = rng.uniform(-0.25, 0.35)
        p["el"] = rng.uniform(2.5, 5.5)
        p["k"] = rng.uniform(12, 28) * (1.15 if p["band"] == "high" else 1.0)
        p["cart_rate"] = rng.uniform(0.07, 0.12)
    return prods


# ----------------------------------------------------------------------------- M2 forecasting
def poisson(rng, lam):
    if lam <= 0:
        return 0
    if lam < 25:
        limit, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= rng.random()
            if p <= limit:
                return k
            k += 1
    return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))


def gen_forecast(rng, prods):
    rows, series = [], {}
    carry = {s: {p["id"] for p in prods if s == "store_001" or rng.random() < 0.92} for s in STORES}
    for store in STORES:
        for p in prods:
            if p["id"] not in carry[store]:
                continue
            i0 = max(0, (p["launch"] - START).days)
            n = N_DAYS - i0
            cat, tags = p["key"], p["tags"]
            tilt = STORE_TILT[store].get(cat, 1.0)
            lam, disc, pflag = [0.0] * n, [0.0] * n, [0] * n
            z, camp_left, camp_disc = 0.0, 0, 0.0
            for j in range(n):
                i = i0 + j
                c = CAL[i]
                if camp_left > 0:
                    d, camp_left = camp_disc, camp_left - 1
                elif c["sale"] > 0 and rng.random() < 0.65:
                    ev = 0.30 if (cat == "electronics" and c["bf"]) else c["sale"]
                    d = max(0.05, round(ev + rng.choice([-0.05, 0, 0]), 2))
                elif c["weekend"] and rng.random() < 0.07:
                    d = rng.choice([0.05, 0.10])
                elif rng.random() < 0.006:
                    camp_disc, camp_left = rng.choice([0.05, 0.10, 0.15, 0.20]), rng.randint(1, 4)
                    d = camp_disc
                else:
                    d = 0.0
                flag = 1 if d > 0 or rng.random() < 0.01 else 0
                z = 0.6 * z + rng.gauss(0, 0.12)
                age = i - (p["launch"] - START).days
                ramp = 0.4 + 0.6 * age / 21 if age < 21 else 1.0
                trend = max(0.3, (1 + STORE_GROWTH * i / N_DAYS) * (1 + p["slope"] * (i - 365) / 365))
                m = (p["base"] * STORE_MULT[store] * tilt * season_mult(cat, tags, i) * DOW_MULT[c["dow"]]
                     * (1 + p["el"] * d) * (1.08 if flag and d == 0 else 1.0) * trend * ramp * math.exp(z)
                     * (1.08 if c["holiday"] and not c["eid_day"] else 1.0))
                if rng.random() < 0.003:
                    m *= rng.uniform(1.8, 3.0)  # unplanned viral spike
                lam[j], disc[j], pflag[j] = m, d, flag
            # stockouts (censored demand)
            so, j, avg = [0] * n, 0, lam[0]
            while j < n:
                p_start = 0.008 + (0.03 if lam[j] > 1.6 * avg else 0)
                avg = 0.9 * avg + 0.1 * lam[j]
                if rng.random() < p_start:
                    dur = rng.choice([1, 1, 1, 2, 2, 3])
                    hrs = [rng.randint(4, 24)] if dur == 1 else [rng.randint(6, 24)] + [24] * (dur - 2) + [rng.randint(4, 20)]
                    for h in hrs:
                        if j < n:
                            so[j] = h
                            j += 1
                    continue
                j += 1
            prices, pid = [], p["id"]
            for j in range(n):
                i = i0 + j
                list_price = round(p["price"] * CAL[i]["infl"], 2)
                avg_price = round(list_price * (1 - disc[j]), 2)
                units = poisson(rng, lam[j] * (1 - so[j] / 24))
                v = p["k"] * 0.5 * (lam[j] + lam[min(j + 1, n - 1)]) * math.exp(rng.gauss(0, 0.12))
                if so[j]:
                    v *= 1 - 0.3 * so[j] / 24
                views = int(round(v))
                carts = max(units, int(round(views * p["cart_rate"] * rng.gauss(1, 0.12))))
                prices.append(avg_price)
                rows.append([store, pid, DAYS[i].isoformat(), units, round(units * avg_price, 2), avg_price,
                             disc[j], pflag[j], CAL[i]["weekend"], CAL[i]["holiday"], so[j], views, carts,
                             p["cat"], p["brand"], p["band"], age_of(p, i)])
            series[(store, pid)] = dict(start=i0, price=prices, stock=so)
    return rows, series


def age_of(p, i):
    return i - (p["launch"] - START).days


# ----------------------------------------------------------------------------- M1 recommendation
HOUR_W = [1, .5, .3, .2, .2, .3, .6, 1, 1.6, 2.2, 2.8, 3, 3, 2.8, 2.6, 2.6, 2.8, 3, 3.2, 3.8, 4.5, 4.8, 4, 2.5]
ENTRY = (["home", "search", "category", "recommendation", "email", "ads"], [30, 25, 20, 12, 6, 7])
TOL = {"low": {"low": 1.6, "mid": 1.0, "high": 0.4}, "mid": {"low": 1.0, "mid": 1.3, "high": 0.8},
       "high": {"low": 0.6, "mid": 1.0, "high": 1.5}}
CITY_AGE = ["18-24", "25-34", "35-44", "45+"]


def gen_events(rng, prods, series):
    by_id = {p["id"]: p for p in prods}
    cat_keys = [c[0] for c in CATEGORIES]
    cat_prods = {k: [p for p in prods if p["key"] == k] for k in cat_keys}
    related = {}
    for a, b in RELATED_PAIRS:
        related.setdefault(f"prod_{a}", []).append(f"prod_{b}")
        related.setdefault(f"prod_{b}", []).append(f"prod_{a}")
    for k in cat_keys:  # neighbours inside a category too
        ids = [p["id"] for p in cat_prods[k]]
        for x, pid in enumerate(ids):
            related.setdefault(pid, []).extend([ids[(x + 1) % 10], ids[(x - 1) % 10]])

    traffic = []
    for i in range(N_DAYS):
        c = CAL[i]
        w = DOW_MULT[c["dow"]] * (0.6 + 0.8 * i / N_DAYS) * (1 + 0.5 * (c["sale"] > 0)) * (1 + 0.3 * c["fitr_pre"])
        traffic.append(w * (1.1 if c["holiday"] else 1.0))
    cum, tot = [], 0.0
    for w in traffic:
        tot += w
        cum.append(tot)

    def avail(store, pid, i):
        s = series.get((store, pid))
        return s is not None and i >= s["start"]

    def cat_weights(u, i):
        if u["favs"] is None:
            base = {k: 1.0 for k in cat_keys}
        else:
            f1, f2 = (u["favs2"] if i >= u["switch"] else u["favs"])
            base = {k: 0.30 / 6 for k in cat_keys}
            base[f1], base[f2] = 0.45, 0.25
        return [base[k] * season_mult(k, (), i) for k in cat_keys], base

    def make_session(u, i):
        store, day = u["store"], DAYS[i]
        registered = u["favs"] is not None
        device = u["device"] if rng.random() < 0.8 else rng.choices(DEVICES, DEV_W)[0]
        hour = rng.choices(range(24), HOUR_W)[0]
        t = datetime(day.year, day.month, day.day, hour, rng.randint(0, 59), rng.randint(0, 59)) - timedelta(hours=5)
        first_src = rng.choices(*ENTRY)[0]
        cw, base = cat_weights(u, i)
        favset = {k for k, v in base.items() if v >= 0.25}
        focus = rng.choices(cat_keys, cw)[0]
        n_items = 1
        while rng.random() < 0.63 and n_items < 10:
            n_items += 1
        ev, carts, seen, prev = [], [], set(), None

        def add(ts, etype, p, dwell=0, qty=0, query="", source="", price=None):
            pr = price if price is not None else series[(store, p["id"])]["price"][i - series[(store, p["id"])]["start"]]
            ev.append((ts, store, u["id"] if registered else "", "" if registered else u["id"], etype, p["id"],
                       p["cat"], query, dwell, qty, pr, device, source))

        for k in range(n_items):
            pick, via = None, None
            r = rng.random()
            if prev is not None and r < 0.30:
                cands = [x for x in related.get(prev, []) if x not in seen and avail(store, x, i)]
                if cands:
                    pick, via = by_id[rng.choice(cands)], "similar_products"
            if pick is None and u["history"] and r < 0.20:
                cands = [x for x in u["history"] if x not in seen and avail(store, x, i)]
                if cands:
                    pick, via = by_id[rng.choice(cands)], "recommendation"
            if pick is None:
                cat = focus if rng.random() < 0.8 else rng.choices(cat_keys, cw)[0]
                cands = [p for p in cat_prods[cat] if p["id"] not in seen and avail(store, p["id"], i)]
                if not cands:
                    cands = [p for p in prods if p["id"] not in seen and avail(store, p["id"], i)]
                w = [p["base"] * season_mult(cat, p["tags"], i) * TOL[u["tol"]][p["band"]] for p in cands]
                pick = rng.choices(cands, w)[0]
            seen.add(pick["id"])
            prev = pick["id"]
            src = via or (first_src if k == 0 else rng.choices(["recommendation", "category", "home", "search"], [40, 30, 15, 15])[0])
            if src == "search":
                add(t, "search", pick, query=rng.choice(pick["queries"]), source="search")
                t += timedelta(seconds=rng.uniform(2, 10))
            if rng.random() < 0.7:
                add(t, "click", pick, source=src)
                t += timedelta(seconds=rng.uniform(1, 4))
            interest = 1.5 if pick["key"] in favset else 0.9
            if rng.random() < 0.15:
                dwell = rng.randint(800, 5000)
            else:
                dwell = int(min(300000, rng.lognormvariate(math.log(15000 * interest), 0.75)))
            dwell = max(500, dwell // 100 * 100)
            add(t, "view", pick, dwell=dwell, source=src)
            sr = series[(store, pick["id"])]
            disc_now = 1 - sr["price"][i - sr["start"]] / round(pick["price"] * CAL[i]["infl"], 2)
            aff = 1.8 if pick["key"] in favset else 0.7
            t_end = t + timedelta(milliseconds=dwell)
            if rng.random() < 0.05 * aff:
                add(t + timedelta(milliseconds=dwell * 0.6), "wishlist", pick, source="product_page")
            p_cart = 0.065 * aff * (1.7 if dwell > 30000 else (0.2 if dwell < 5000 else 1.0)) * (1 + 3 * disc_now)
            if rng.random() < p_cart:
                qty = rng.choices([1, 2, 3], [80, 15, 5])[0]
                tc = t_end + timedelta(seconds=rng.uniform(2, 10))
                add(tc, "add_to_cart", pick, qty=qty, source="product_page")
                carts.append((pick, qty))
                t_end = tc
            t = t_end + timedelta(seconds=rng.uniform(5, 40))
            u["history"].append(pick["id"])
        for pick, qty in carts:  # checkout
            sr = series[(store, pick["id"])]
            if sr["stock"][i - sr["start"]] >= 20:
                continue
            if rng.random() < (0.38 if registered else 0.20):
                t += timedelta(seconds=rng.uniform(20, 120))
                add(t, "purchase", pick, qty=qty, source="checkout")
                u["history"].append(pick["id"])
        del u["history"][:-40]
        return ev

    users, anons = [], []
    store_w = [STORE_MULT[s] for s in STORES]
    for n in range(N_USERS):
        f = rng.choices(range(8), [p for p in [1.4, 1.2, 1.3, 0.8, 1.2, 1.0, 0.8, 1.0]])[0]
        f2 = rng.choice([x for x in range(8) if x != f])
        favs = (cat_keys[f], cat_keys[f2])
        if rng.random() < 0.15:  # interest drift
            g = rng.choice([x for x in range(8) if x not in (f, f2)])
            favs2, switch = (cat_keys[g], cat_keys[f2]), int(N_DAYS * rng.uniform(0.4, 0.8))
        else:
            favs2, switch = favs, N_DAYS + 1
        users.append(dict(id=f"user_{101 + n}", store=rng.choices(STORES, store_w)[0], signup=int(N_DAYS * 0.9 * rng.random() ** 1.3),
                          device=rng.choices(DEVICES, DEV_W)[0], tol=rng.choices(["low", "mid", "high"], [30, 50, 20])[0],
                          age=rng.choice(CITY_AGE), favs=favs, favs2=favs2, switch=switch, history=[]))
    for n in range(N_ANON):
        anons.append(dict(id=f"anon_{7001 + n}", store=rng.choices(STORES, store_w)[0], signup=0,
                          device=rng.choices(DEVICES, DEV_W)[0], tol=rng.choices(["low", "mid", "high"], [30, 50, 20])[0],
                          favs=None, history=[]))

    sessions = []  # (start_ts, events)
    def sample_days(lo, k):
        base = cum[lo - 1] if lo else 0.0
        return sorted(min(N_DAYS - 1, bisect.bisect_left(cum, base + rng.random() * (tot - base))) for _ in range(k))

    for u in users:
        frac = (N_DAYS - u["signup"]) / N_DAYS
        n = int(min(120, max(1, rng.lognormvariate(math.log(14), 0.8) * (0.3 + 0.7 * frac))))
        idxs = [u["signup"]] + sample_days(u["signup"], n - 1)
        for i in sorted(idxs):
            e = make_session(u, i)
            sessions.append((e[0][0], e))
    for u in anons:
        for i in sample_days(0, 1 + poisson(rng, 0.6)):
            e = make_session(u, i)
            sessions.append((e[0][0], e))

    sessions.sort(key=lambda s: s[0])
    rows = []
    for sn, (_, evs) in enumerate(sessions, 1):
        for e in sorted(evs, key=lambda x: x[0]):
            rows.append((e, f"sess_{sn:06d}"))
    rows.sort(key=lambda r: r[0][0])
    out = []
    for n, (e, sess) in enumerate(rows, 1):
        ts, store, uid, aid, et, pid, cat, q, dwell, qty, price, dev, src = e
        out.append([f"evt_{n:06d}", store, uid, aid, sess, et, pid, cat, q, dwell, qty, price, dev, src,
                    ts.strftime("%Y-%m-%dT%H:%M:%SZ")])
    urows = [[u["id"], u["store"], (START + timedelta(u["signup"])).isoformat(), u["device"], u["age"]] for u in users]
    return out, urows


# ----------------------------------------------------------------------------- output
FC_HEADER = ["store_id", "product_id", "day", "units_sold", "revenue", "avg_price", "discount_pct", "promo_flag",
             "is_weekend", "is_holiday", "stockout_hours", "views", "cart_adds", "category_id", "brand",
             "price_band", "product_age_days"]
EV_HEADER = ["event_id", "store_id", "user_id", "anon_id", "session_id", "event_type", "product_id", "category_id",
             "search_query", "dwell_ms", "quantity", "price", "device", "source", "event_ts"]
PR_HEADER = ["product_id", "product_name", "category_id", "brand", "base_price", "price_band", "launch_date", "season_tag"]
US_HEADER = ["user_id", "home_store_id", "signup_date", "primary_device", "age_group"]


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def col(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def write_xlsx(path, sheets):
    """sheets: [(name, header, rows, [col widths] | None)] -> minimal .xlsx (inline strings, frozen bold header)."""
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    letters = [col(i) for i in range(30)]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                   '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
                   + "".join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                             for i in range(1, len(sheets) + 1)) + "</Types>")
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="{ns}" '
                   'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                   + "".join(f'<sheet name="{escape(s[0])}" sheetId="{i}" r:id="rId{i}"/>' for i, s in enumerate(sheets, 1))
                   + "</sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
                             for i in range(1, len(sheets) + 1))
                   + f'<Relationship Id="rId{len(sheets) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>')
        z.writestr("xl/styles.xml", f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><styleSheet xmlns="{ns}">'
                   '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
                   '<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>'
                   '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
                   '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
                   '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
                   '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/></cellXfs></styleSheet>')
        for si, (name, header, rows, widths) in enumerate(sheets, 1):
            with z.open(f"xl/worksheets/sheet{si}.xml", "w", force_zip64=True) as f:
                f.write((f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><worksheet xmlns="{ns}"><sheetViews><sheetView workbookViewId="0">'
                         '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
                         '<sheetFormatPr defaultRowHeight="15"/>'
                         + ("<cols>" + "".join(f'<col min="{k}" max="{k}" width="{w}" customWidth="1"/>' for k, w in enumerate(widths, 1)) + "</cols>" if widths else "")
                         + "<sheetData>").encode())
                buf = ['<row r="1">' + "".join(f'<c r="{letters[k]}1" s="1" t="inlineStr"><is><t>{escape(h)}</t></is></c>' for k, h in enumerate(header)) + "</row>"]
                for rn, row in enumerate(rows, 2):
                    cells = []
                    for k, v in enumerate(row):
                        if v is None or v == "":
                            continue
                        if isinstance(v, str):
                            cells.append(f'<c r="{letters[k]}{rn}" t="inlineStr"><is><t>{escape(v)}</t></is></c>')
                        else:
                            cells.append(f'<c r="{letters[k]}{rn}"><v>{v}</v></c>')
                    buf.append(f'<row r="{rn}">' + "".join(cells) + "</row>")
                    if len(buf) >= 5000:
                        f.write("".join(buf).encode())
                        buf = []
                f.write(("".join(buf) + f'</sheetData><autoFilter ref="A1:{letters[len(header) - 1]}{len(rows) + 1}"/></worksheet>').encode())


def main():
    rng = random.Random(SEED)
    prods = build_products(rng)
    print("generating forecasting data ...")
    fc, series = gen_forecast(rng, prods)
    print(f"  {len(fc):,} rows")
    print("generating recommendation events ...")
    ev, users = gen_events(random.Random(SEED + 1), prods, series)
    print(f"  {len(ev):,} events, {len(users):,} users")
    pr = [[p["id"], p["name"], p["cat"], p["brand"], p["price"], p["band"], p["launch"].isoformat(),
           "/".join(t for t in p["tags"] if t in ("winter", "summer", "school", "ramzan_food", "eid"))] for p in prods]
    write_csv(OUT / "sales" / "forecasting_daily.csv", FC_HEADER, fc)
    write_csv(OUT / "events" / "recommendation_events.csv", EV_HEADER, ev)
    write_csv(OUT / "products" / "products.csv", PR_HEADER, pr)
    write_csv(OUT / "events" / "users.csv", US_HEADER, users)
    cut = DAYS[int(N_DAYS * 0.8) - 1]
    readme = [
        ["Item", "Details"],
        ["What this is", "SYNTHETIC dataset in the ml_training_data_reference.xlsx schema, generated by data/seed/generate_ml_training_data.py "
                         f"(seed {SEED}). Use for developing/validating the M1 recommender and M2 forecaster; report real-data results separately (RetailRocket / Online Retail II)."],
        ["Coverage", f"{START} to {END} ({N_DAYS} days), 3 stores, 80 products, 8 categories, {N_USERS} registered users + {N_ANON} anonymous visitors."],
        ["Forecasting_Daily", f"{len(fc):,} rows; one row per store+product+day (no duplicates; products start at their launch date). Target = units_sold."],
        ["Recommendation_Events", f"{len(ev):,} events. Registered rows have user_id and blank anon_id; anonymous rows the reverse. Timestamps are UTC."],
        ["Suggested forecast split", f"Time-based: train {START} to {cut}, test {cut + timedelta(1)} to {END}. Use rolling-origin folds inside train. No random split."],
        ["Suggested rec split", "Hold out each user's last ~20% of events in time (or all events after the cut date); compare against a popularity baseline."],
        ["Built-in signal (forecast)", "Zipf product popularity, weekday effect, Ramzan/Eid/winter/summer/back-to-school seasonality, sale events (11.11, Black Friday, 14 Aug), "
                                       "price elasticity, growth trend, new-product ramp, AR(1) noise, rare viral spikes, stockouts (stockout_hours>0 => censored demand), 2025/2026 price inflation."],
        ["Built-in signal (recs)", "Each user has 2 favourite categories (15% drift to a new one mid-window), a price tolerance, repeat interest in seen products, "
                                   "related-product paths, funnel view->cart ~10% -> purchase ~35% of carts (guest checkout lower). Purchases skip products that are stocked out; prices match Forecasting_Daily."],
        ["Caveats", "Events are a traffic SAMPLE and do not reconcile to total units_sold. Islamic holiday dates are approximate. Data is synthetic: real-world accuracy is not implied."],
        ["Other files", "products.csv (catalog), users.csv (pseudonymous users), and CSV copies of both main sheets under data/processed/."],
    ]
    print("writing xlsx ...")
    write_xlsx(OUT / "ml_training_data_full.xlsx", [
        ("Forecasting_Daily", FC_HEADER, fc, None),
        ("Recommendation_Events", EV_HEADER, ev, None),
        ("Products", PR_HEADER, pr, None),
        ("Users", US_HEADER, users, None),
        ("README", readme[0], readme[1:], [26, 150]),
    ])
    print("done ->", OUT)


if __name__ == "__main__":
    main()
