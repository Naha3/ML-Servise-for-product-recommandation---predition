"""Helpers shared by both models."""

import pandas as pd


def complete_as_of(daily_volume: pd.Series, min_ratio: float = 0.25) -> pd.Timestamp:
    """Last day with COMPLETE data.

    `daily_volume` is total activity per day (index = date). The newest days of a live
    system are partial or a trickle of test traffic, which would look like a demand
    collapse. A day counts as complete when its volume is at least `min_ratio` of the
    median day; the cut-off is the last complete day.
    """
    vol = daily_volume.sort_index()
    vol.index = pd.to_datetime(vol.index)
    median = float(vol.median()) if len(vol) else 0.0
    if median <= 0:
        return vol.index.max()
    complete = vol[vol >= min_ratio * median]
    return complete.index.max()
