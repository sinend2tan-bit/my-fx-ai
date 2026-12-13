"""Time-continuity checks for hourly FX forecast evaluation.

The rule intentionally matches scanner._forward_bar_gap_allowed:
- consecutive one-hour bars are accepted;
- a Friday/Saturday-to-Monday market-closure jump up to 80 hours is accepted;
- other gaps, duplicate timestamps, and reverse ordering are rejected.
"""

import pandas as pd


def forward_hourly_bar_gap_allowed(prev_ts, next_ts):
    """Return whether two adjacent timezone-aware hourly bars form an allowed step.

    Production callers normalize intraday provider timestamps to UTC before
    invoking this rule. Naive timestamps are never assumed to be UTC.
    """
    if getattr(prev_ts, "tzinfo", None) is None or getattr(next_ts, "tzinfo", None) is None:
        return False
    diff = next_ts - prev_ts
    if diff <= pd.Timedelta(0):
        return False
    if diff == pd.Timedelta(hours=1):
        return True
    if prev_ts.weekday() in (4, 5) and next_ts.weekday() == 0:
        return diff <= pd.Timedelta(hours=80)
    return False


def has_contiguous_hourly_window(index):
    """Return True only when every adjacent pair in an hourly window is valid."""
    timestamps = pd.DatetimeIndex(index)
    if timestamps.tz is None or timestamps.hasnans:
        return False
    return all(
        forward_hourly_bar_gap_allowed(timestamps[i], timestamps[i + 1])
        for i in range(len(timestamps) - 1)
    )


def split_hourly_segments(frame):
    """Split a validated hourly DataFrame at every disallowed timestamp gap.

    The input must already be timestamp-normalized, timezone-aware, unique, and
    chronologically ordered. The existing continuity rule is the single source
    of truth, including the accepted weekend market closure.
    """
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("hourly segment input requires a timezone-aware DatetimeIndex")
    timestamps = frame.index
    if timestamps.hasnans:
        raise ValueError("hourly segment index contains NaT")
    if timestamps.has_duplicates or not timestamps.is_monotonic_increasing:
        raise ValueError("hourly segment index must be unique and increasing")
    if len(frame) == 0:
        return []

    segments = []
    start = 0
    for position in range(1, len(frame)):
        if not forward_hourly_bar_gap_allowed(
            timestamps[position - 1], timestamps[position]
        ):
            segments.append(frame.iloc[start:position].copy())
            start = position
    segments.append(frame.iloc[start:].copy())
    return segments


def forward_four_hour_bar_gap_allowed(prev_ts, next_ts):
    """Return whether adjacent UTC 4h bucket starts form an allowed step.

    Consecutive 4h buckets are continuous. The observed complete-bucket
    weekend transition on this UTC grid is exactly Friday 16:00 to Monday
    00:00 (56 hours). Wider or shorter jumps are not inferred to be closure:
    they could conceal a missing reopened bucket.
    """
    diff = next_ts - prev_ts
    if diff <= pd.Timedelta(0):
        return False
    if diff == pd.Timedelta(hours=4):
        return True
    if (
        prev_ts.weekday() == 4
        and prev_ts.hour == 16
        and next_ts.weekday() == 0
        and next_ts.hour == 0
    ):
        return diff == pd.Timedelta(hours=56)
    return False


def has_contiguous_four_hourly_window(index):
    """Return True only when every adjacent pair follows the 4h time rule."""
    timestamps = pd.DatetimeIndex(index)
    if timestamps.tz is None or str(timestamps.tz) != "UTC" or timestamps.hasnans:
        return False
    if timestamps.has_duplicates or not timestamps.is_monotonic_increasing:
        return False
    if any(
        ts.minute != 0 or ts.second != 0 or ts.microsecond != 0
        or ts.nanosecond != 0 or ts.hour % 4 != 0
        for ts in timestamps
    ):
        return False
    return all(
        forward_four_hour_bar_gap_allowed(timestamps[i], timestamps[i + 1])
        for i in range(len(timestamps) - 1)
    )


def split_four_hour_segments(frame):
    """Split validated UTC 4h bars at disallowed gaps, preserving weekend spans."""
    if (
        not isinstance(frame.index, pd.DatetimeIndex)
        or frame.index.tz is None
        or str(frame.index.tz) != "UTC"
    ):
        raise ValueError("4h segment input requires a UTC DatetimeIndex")
    timestamps = frame.index
    if timestamps.hasnans:
        raise ValueError("4h segment index contains NaT")
    if timestamps.has_duplicates or not timestamps.is_monotonic_increasing:
        raise ValueError("4h segment index must be unique and increasing")
    if any(
        ts.minute != 0 or ts.second != 0 or ts.microsecond != 0
        or ts.nanosecond != 0 or ts.hour % 4 != 0
        for ts in timestamps
    ):
        raise ValueError("4h segment index must align to the UTC 4h grid")
    if len(frame) == 0:
        return []

    segments = []
    start = 0
    for position in range(1, len(frame)):
        if not forward_four_hour_bar_gap_allowed(
            timestamps[position - 1], timestamps[position]
        ):
            segments.append(frame.iloc[start:position].copy())
            start = position
    segments.append(frame.iloc[start:].copy())
    return segments
