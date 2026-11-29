"""Event calendar for the demand forecaster (ported from platform-prediction-demo's
calendar_build.py, with the range extended so FUTURE dates have event features too).

Hijri observances (Ramzan, Eid ul-Fitr, Eid ul-Adha) come from hijridate, so they
shift ~11 days earlier every year on their own. Diwali has no fixed Gregorian rule, so its
dates are listed (2026-2028 are the published festival dates).
"""

from datetime import date, timedelta
from functools import lru_cache

from hijridate import Hijri

START = date(2021, 1, 1)
END = date(2029, 12, 31)

EVENT_NAMES = ["ramzan", "eid_fitr", "eid_adha", "diwali", "christmas", "black_friday", "sale_1111"]

_DIWALI = [
    date(2021, 11, 4), date(2022, 10, 24), date(2023, 11, 12), date(2024, 11, 1),
    date(2025, 10, 20), date(2026, 11, 8), date(2027, 10, 29), date(2028, 10, 17),
    date(2029, 11, 5),
]


def _hijri_range(year: int, month: int, day_from: int, day_to: int) -> list[date]:
    out: list[date] = []
    for d in range(day_from, day_to + 1):
        try:
            g = Hijri(year, month, d).to_gregorian()
        except ValueError:
            continue
        out.append(date(g.year, g.month, g.day))
    return out


def _black_friday(year: int) -> date:
    d = date(year, 11, 1)
    fridays = []
    while d.month == 11:
        if d.weekday() == 4:
            fridays.append(d)
        d += timedelta(1)
    return fridays[3]  # 4th Friday


@lru_cache(maxsize=1)
def event_dates() -> dict[str, list[date]]:
    ramzan: list[date] = []
    eid_fitr: list[date] = []
    eid_adha: list[date] = []
    for hy in range(1441, 1452):  # Gregorian ~2019-2030
        ramzan += _hijri_range(hy, 9, 1, 30)
        eid_fitr += _hijri_range(hy, 10, 1, 3)
        eid_adha += _hijri_range(hy, 12, 10, 13)

    def within(days: list[date]) -> list[date]:
        return sorted({d for d in days if START <= d <= END})

    years = range(START.year, END.year + 1)
    return {
        "ramzan": within(ramzan),
        "eid_fitr": within(eid_fitr),
        "eid_adha": within(eid_adha),
        "diwali": within(_DIWALI),
        "christmas": [date(y, 12, 25) for y in years],
        "black_friday": [_black_friday(y) for y in years],
        "sale_1111": [date(y, 11, 11) for y in years],
    }


def nearest_offset(d: date, dates: list[date], clip: int = 90) -> int:
    """Signed days to the closest event: negative = the event already passed."""
    diffs = [(d - e).days for e in dates]
    off = min(diffs, key=abs)
    return max(-clip, min(clip, -off))
