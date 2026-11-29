"""Master event calendar — one row per date, shared by the data generator and
train_demo.py (doc: Complete Business Model: Marketplace Prediction System,
section 4 "Master event calendar"). Hijri (Ramzan/Eid) dates come from
hijri-converter; everything else is a fixed Gregorian rule.
"""

from datetime import date, timedelta

from hijri_converter import Hijri, Gregorian

START = date(2022, 1, 1)
END = date(2025, 12, 31)
N_DAYS = (END - START).days + 1
DATES = [START + timedelta(i) for i in range(N_DAYS)]

EVENT_NAMES = ["ramzan", "eid_fitr", "eid_adha", "diwali", "christmas", "black_friday", "sale_1111"]


def _hijri_range(hijri_year, hijri_month, day_from, day_to):
    """Gregorian dates for [day_from, day_to] of a Hijri month/year."""
    out = []
    for d in range(day_from, day_to + 1):
        try:
            out.append(Hijri(hijri_year, hijri_month, d).to_gregorian())
        except ValueError:
            continue
    return [date(g.year, g.month, g.day) for g in out]


def _black_friday(year):
    """4th Friday of November."""
    d = date(year, 11, 1)
    fridays = []
    while d.month == 11:
        if d.weekday() == 4:
            fridays.append(d)
        d += timedelta(1)
    return fridays[3]


def build_islamic_dates():
    """Returns dict: name -> list[date] (every day of that observance, every
    Hijri year that overlaps 2022-2025)."""
    ramzan_days, eid_fitr_days, eid_adha_days = [], [], []
    for hy in range(1443, 1448):  # covers Gregorian 2021-2026
        ramzan_days += _hijri_range(hy, 9, 1, 30)
        eid_fitr_days += _hijri_range(hy, 10, 1, 3)
        eid_adha_days += _hijri_range(hy, 12, 10, 13)
    return {
        "ramzan": sorted(set(d for d in ramzan_days if START <= d <= END)),
        "eid_fitr": sorted(set(d for d in eid_fitr_days if START <= d <= END)),
        "eid_adha": sorted(set(d for d in eid_adha_days if START <= d <= END)),
    }


def build_calendar():
    """Returns (CAL: dict date->row, EVENT_DATES: dict name-> sorted list[date])."""
    islamic = build_islamic_dates()

    diwali_days = {
        date(2022, 10, 24), date(2023, 11, 12), date(2024, 11, 1), date(2025, 10, 20),
    }
    christmas_days = {date(y, 12, 25) for y in range(2022, 2026)}
    sale_1111_days = {date(y, 11, 11) for y in range(2022, 2026)}
    black_friday_days = {_black_friday(y) for y in range(2022, 2026)}

    EVENT_DATES = {
        "ramzan": islamic["ramzan"],
        "eid_fitr": islamic["eid_fitr"],
        "eid_adha": islamic["eid_adha"],
        "diwali": sorted(diwali_days),
        "christmas": sorted(christmas_days),
        "black_friday": sorted(black_friday_days),
        "sale_1111": sorted(sale_1111_days),
    }

    ramzan_set = set(islamic["ramzan"])
    eid_fitr_set = set(islamic["eid_fitr"])
    eid_adha_set = set(islamic["eid_adha"])

    def season(d: date) -> str:
        m = d.month
        if m in (12, 1, 2):
            return "sardi"
        if m in (3, 4, 5):
            return "garmi"
        if m in (6, 7, 8):
            return "monsoon" if m in (7, 8) else "garmi"
        return "monsoon" if m == 9 else "khizan"

    CAL = {}
    for d in DATES:
        event = "none"
        religion = "none"
        if d in eid_fitr_set:
            event, religion = "eid_ul_fitr", "islam"
        elif d in eid_adha_set:
            event, religion = "eid_ul_adha", "islam"
        elif d in ramzan_set:
            event, religion = "ramzan", "islam"
        elif d in diwali_days:
            event, religion = "diwali", "hindu"
        elif d in christmas_days:
            event, religion = "christmas", "christian"
        elif d in black_friday_days:
            event, religion = "black_friday", "commercial"
        elif d in sale_1111_days:
            event, religion = "sale_11_11", "commercial"
        elif d.month == 8 and d.day == 14:
            event, religion = "independence_day", "national"
        elif d.month == 3 and d.day == 23:
            event, religion = "pakistan_day", "national"
        elif d.month == 2 and d.day == 5:
            event, religion = "kashmir_day", "national"
        elif d.month == 12 and d.day == 25:
            event, religion = "christmas", "christian"  # quaid-e-azam day shares the date

        is_school_season = (d.month == 8 and d.day >= 10) or (d.month == 9 and d.day <= 20)
        is_shadi_season = d.month in (11, 12, 1, 2)

        CAL[d] = dict(
            date=d,
            dow=d.weekday(),
            is_weekend=d.weekday() >= 5,
            event=event,
            religion=religion,
            season=season(d),
            is_school_season=is_school_season,
            is_shadi_season=is_shadi_season,
        )

    return CAL, EVENT_DATES


if __name__ == "__main__":
    cal, ev = build_calendar()
    print(f"{N_DAYS} days, {START} .. {END}")
    for name, dates_ in ev.items():
        print(f"{name}: {len(dates_)} days, e.g. {dates_[:3]}")
