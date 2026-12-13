"""Regression tests for hourly forecast-window continuity."""

import numpy as np
import pandas as pd

from aifx_ohlc_validation import (
    add_4h_bucket_diagnostics,
    clean_ohlc_source,
    ohlc_valid_mask,
)

import scanner
from aifx_indicator_utils import ema_with_warmup
from aifx_time_validation import (
    forward_hourly_bar_gap_allowed,
    has_contiguous_hourly_window,
    split_hourly_segments,
    forward_four_hour_bar_gap_allowed,
    has_contiguous_four_hourly_window,
    split_four_hour_segments,
)


def test_consecutive_hourly_bars_are_allowed():
    idx = pd.date_range("2026-11-09 00:00", periods=9, freq="h", tz="UTC")
    assert has_contiguous_hourly_window(idx)


def test_friday_to_monday_market_closure_is_allowed():
    idx = pd.DatetimeIndex([
        "2026-11-06 20:00+00:00",  # Friday
        "2026-11-06 21:00+00:00",
        "2026-11-09 00:00+00:00",  # Monday
    ])
    assert has_contiguous_hourly_window(idx)


def test_weekend_gap_exactly_80_hours_is_allowed():
    # Friday 00:00 UTC -> Monday 08:00 UTC is exactly the configured limit.
    idx = pd.DatetimeIndex([
        "2026-11-06 00:00+00:00",
        "2026-11-09 08:00+00:00",
    ])
    assert (idx[1] - idx[0]) == pd.Timedelta(hours=80)
    assert has_contiguous_hourly_window(idx)


def test_weekend_gap_over_80_hours_is_rejected():
    # One hour beyond the configured limit must not be treated as market closure.
    idx = pd.DatetimeIndex([
        "2026-11-06 00:00+00:00",
        "2026-11-09 09:00+00:00",
    ])
    assert (idx[1] - idx[0]) == pd.Timedelta(hours=81)
    assert not has_contiguous_hourly_window(idx)


def test_weekday_missing_hour_is_rejected():
    idx = pd.DatetimeIndex([
        "2026-11-09 09:00+00:00",
        "2026-11-09 10:00+00:00",
        "2026-11-09 12:00+00:00",
    ])
    assert not has_contiguous_hourly_window(idx)


def test_duplicate_or_reverse_timestamps_are_rejected():
    friday = pd.Timestamp("2026-11-06 20:00+00:00")
    assert not forward_hourly_bar_gap_allowed(friday, friday)
    assert not forward_hourly_bar_gap_allowed(
        friday + pd.Timedelta(hours=1), friday
    )


def test_sunday_to_monday_gap_is_not_assumed_to_be_weekend_closure():
    idx = pd.DatetimeIndex([
        "2026-11-08 23:00+00:00",
        "2026-11-09 01:00+00:00",
    ])
    assert not has_contiguous_hourly_window(idx)



def test_app_and_scanner_gap_rules_remain_identical():
    """App's shared helper must not drift from Scanner's forward-evaluation rule."""
    cases = [
        ("2026-11-06 20:00+00:00", "2026-11-06 21:00+00:00"),
        ("2026-11-06 00:00+00:00", "2026-11-09 08:00+00:00"),
        ("2026-11-06 00:00+00:00", "2026-11-09 09:00+00:00"),
        ("2026-11-09 09:00+00:00", "2026-11-09 11:00+00:00"),
        ("2026-11-06 20:00+00:00", "2026-11-06 20:00+00:00"),
        ("2026-11-06 21:00+00:00", "2026-11-06 20:00+00:00"),
        ("2026-11-08 23:00+00:00", "2026-11-09 01:00+00:00"),
    ]
    for previous, following in cases:
        previous = pd.Timestamp(previous)
        following = pd.Timestamp(following)
        assert forward_hourly_bar_gap_allowed(previous, following) == (
            scanner._forward_bar_gap_allowed(previous, following)
        )



def _extract_app_forecast_updater():
    """Extract the production update_forecast_history function without running Streamlit UI."""
    import ast
    from datetime import datetime
    from pathlib import Path
    from zoneinfo import ZoneInfo

    import numpy as np

    source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    node = next(
        item for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == "update_forecast_history"
    )
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "np": np,
        "pd": pd,
        "datetime": datetime,
        "JST": ZoneInfo("Asia/Tokyo"),
        "LOOKAHEAD_BARS": 8,
        "has_contiguous_hourly_window": has_contiguous_hourly_window,
        "_normalise_timestamp": lambda value: pd.Timestamp(value).isoformat(),
        "save_forecast_history": lambda _items: None,
    }
    exec(compile(module, "app.py", "exec"), namespace)
    return namespace["update_forecast_history"]


def test_app_forecast_is_not_scored_across_weekday_gap():
    updater = _extract_app_forecast_updater()
    idx = pd.DatetimeIndex([
        "2026-11-09 09:00+00:00",
        "2026-11-09 10:00+00:00",
        "2026-11-09 12:00+00:00",
    ])
    frame = pd.DataFrame({"Close": [150.0, 150.1, 150.2]}, index=idx)
    item = {
        "ticker": "USDJPY=X",
        "interval": "1h",
        "status": "PENDING",
        "bar_timestamp": idx[0].isoformat(),
        "reference_close": 150.0,
        "signal": "BUY",
        "horizon_bars": 2,
    }
    result = updater([item], frame, "USDJPY=X", "1h")
    assert result[0]["status"] == "UNEVALUABLE_DISCONTINUOUS"
    assert "不連続" in result[0]["evaluation_note"]
    assert "evaluated_close" not in result[0]




def test_app_forecast_does_not_score_malformed_index():
    updater = _extract_app_forecast_updater()
    frame = pd.DataFrame({"Close": [150.0, 150.1]}, index=["not-a-time", "also-invalid"])
    item = {
        "ticker": "USDJPY=X",
        "interval": "1h",
        "status": "PENDING",
        "bar_timestamp": "2026-11-09T09:00:00+00:00",
        "reference_close": 150.0,
        "signal": "BUY",
        "horizon_bars": 1,
    }
    result = updater([item], frame, "USDJPY=X", "1h")
    assert result[0]["status"] == "PENDING"
    assert "evaluated_at" not in result[0]



def test_app_forecast_does_not_score_naive_saved_timestamp():
    updater = _extract_app_forecast_updater()
    idx = pd.date_range("2026-11-09 09:00", periods=3, freq="h", tz="UTC")
    frame = pd.DataFrame({"Close": [150.0, 150.1, 150.2]}, index=idx)
    item = {
        "ticker": "USDJPY=X",
        "interval": "1h",
        "status": "PENDING",
        "bar_timestamp": "2026-11-09T09:00:00",
        "reference_close": 150.0,
        "signal": "BUY",
        "horizon_bars": 2,
    }
    result = updater([item], frame, "USDJPY=X", "1h")
    assert result[0]["status"] == "PENDING"
    assert "evaluated_close" not in result[0]
    assert "evaluated_at" not in result[0]



def test_app_forecast_scoring_remains_available_for_contiguous_window():
    updater = _extract_app_forecast_updater()
    idx = pd.date_range("2026-11-09 09:00", periods=3, freq="h", tz="UTC")
    frame = pd.DataFrame({"Close": [150.0, 150.1, 150.2]}, index=idx)
    item = {
        "ticker": "USDJPY=X",
        "interval": "1h",
        "status": "PENDING",
        "bar_timestamp": idx[0].isoformat(),
        "reference_close": 150.0,
        "signal": "BUY",
        "horizon_bars": 2,
    }
    result = updater([item], frame, "USDJPY=X", "1h")
    assert result[0]["status"] == "CORRECT"
    assert result[0]["evaluated_close"] == 150.2





def test_entry_tracking_does_not_score_malformed_index():
    updater = _extract_app_entry_tracking_updater()
    frame = pd.DataFrame(
        {"Low": [150.0, 150.0], "High": [150.2, 150.2]},
        index=["not-a-time", "also-invalid"],
    )
    item = {
        "ticker": "USDJPY=X",
        "interval": "1h",
        "status": "PENDING",
        "bar_timestamp": "2026-11-09T09:00:00+00:00",
        "candidate_price": 150.1,
    }
    result = updater([item], frame, "USDJPY=X", "1h")
    assert result[0]["status"] == "PENDING"
    assert "touch_bar_timestamp" not in result[0]
    assert "evaluated_at" not in result[0]



def test_entry_tracking_does_not_score_naive_saved_timestamp():
    updater = _extract_app_entry_tracking_updater()
    idx = pd.date_range("2026-11-09 09:00", periods=3, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {"Low": [150.0, 150.0, 150.0], "High": [150.2, 150.2, 150.2]},
        index=idx,
    )
    item = {
        "ticker": "USDJPY=X",
        "interval": "1h",
        "status": "PENDING",
        "bar_timestamp": "2026-11-09T09:00:00",
        "candidate_price": 150.1,
    }
    result = updater([item], frame, "USDJPY=X", "1h")
    assert result[0]["status"] == "PENDING"
    assert "touch_bar_timestamp" not in result[0]
    assert "evaluated_at" not in result[0]



def _app_load_and_process_with_frame(frame):
    """Run the current App loader via the same AST-isolation approach as stage-1 tests."""
    import ast
    from pathlib import Path

    import numpy as np

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    def extract(name):
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                fn = ast.parse(ast.unparse(node)).body[0]
                fn.decorator_list = []
                return fn
        raise KeyError(name)

    def literal(name):
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name
                for target in node.targets
            ):
                return ast.literal_eval(node.value)
        raise KeyError(name)

    class StreamlitStub:
        def __init__(self):
            self.warnings = []
            self.session_state = {}

        def warning(self, message):
            self.warnings.append(str(message))

    class YFinanceStub:
        @staticmethod
        def download(*args, **kwargs):
            return frame.copy()

    st = StreamlitStub()
    namespace = {
        "pd": pd,
        "np": np,
        "ema_with_warmup": ema_with_warmup,
        "EMA200_MIN_PERIODS": literal("EMA200_MIN_PERIODS"),
        "yf": YFinanceStub,
        "st": st,
        "FEATURE_COLUMNS": literal("FEATURE_COLUMNS"),
        "DEFAULT_SPREAD_PIPS": literal("DEFAULT_SPREAD_PIPS"),
        "LOOKAHEAD_BARS": literal("LOOKAHEAD_BARS"),
        "has_contiguous_hourly_window": has_contiguous_hourly_window,
        "ohlc_valid_mask": ohlc_valid_mask,
        "clean_ohlc_source": clean_ohlc_source,
        "add_4h_bucket_diagnostics": add_4h_bucket_diagnostics,
        "_LOAD_STOP_REASONS": {},
        "_LOAD_STOP_WARNED": set(),
    }
    for name in (
        "flatten_yf_df",
        "calculate_rsi",
        "_load_and_process_data_cached",
        "get_load_stop_reason",
        "load_and_process_data",
    ):
        module = ast.Module(body=[extract(name)], type_ignores=[])
        ast.fix_missing_locations(module)
        exec(compile(module, "app.py", "exec"), namespace)
    output = namespace["load_and_process_data"]("USDJPY=X", "60d", "1h")
    return output, st


def test_app_training_labels_skip_weekday_gap_and_count_reason():
    idx = pd.date_range("2026-01-05 00:00", periods=500, freq="h", tz="UTC")
    increments = np.resize(np.array([0.03, -0.02, 0.01, -0.01]), len(idx))
    close = 150.0 + np.cumsum(increments)
    open_ = np.concatenate(([close[0]], close[:-1]))
    frame = pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) + 0.08,
            "Low": np.minimum(open_, close) - 0.08,
            "Close": close,
            "Volume": np.full(len(idx), 1_000_000.0),
        },
        index=idx,
    )
    gap_timestamp = idx[244]
    frame = frame.drop(index=gap_timestamp)

    output, st = _app_load_and_process_with_frame(frame)
    assert output is not None
    assert st.warnings == []
    quality = output.attrs["data_quality"]
    assert quality["dropped_label_discontinuous"] > 0
    assert quality["dropped_label_insufficient_future"] == 8
    assert quality["trainable_rows"] == (
        quality["feature_rows"]
        - quality["dropped_label_discontinuous"]
        - quality["dropped_label_insufficient_future"]
        - quality["dropped_label_other"]
    )
    # Gapを含む予測窓のシグナル行は、TargetがNaNのまま残る。
    assert pd.isna(output.loc[idx[240], "Target"])


# ---------------------------------------------------------------------------
# Feature calculations must reset at weekday gaps, but not at market closure.
# ---------------------------------------------------------------------------

def _synthetic_ohlcv(index):
    increments = np.resize(np.array([0.03, -0.02, 0.01, -0.01]), len(index))
    close = 150.0 + np.cumsum(increments)
    open_ = np.concatenate(([close[0]], close[:-1]))
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) + 0.08,
            "Low": np.minimum(open_, close) - 0.08,
            "Close": close,
            "Volume": np.full(len(index), 1_000_000.0),
        },
        index=index,
    )


def test_scanner_indicators_reset_after_weekday_gap():
    idx = pd.date_range("2026-01-05 00:00", periods=300, freq="h", tz="UTC")
    gap_pos = 100
    frame = _synthetic_ohlcv(idx.delete(gap_pos))
    segments = split_hourly_segments(frame)
    out = pd.concat([scanner.add_indicators(segment) for segment in segments]).sort_index()
    first_after_gap = idx[gap_pos + 1]
    later_after_gap = idx[gap_pos + 30]

    assert pd.isna(out.loc[first_after_gap, "Return_1"])
    assert pd.isna(out.loc[first_after_gap, "Return_5"])
    assert pd.notna(out.loc[later_after_gap, "Return_1"])
    assert pd.notna(out.loc[later_after_gap, "Return_5"])


def test_scanner_indicators_do_not_reset_for_allowed_friday_monday_closure():
    friday = pd.Timestamp("2026-01-09 20:00", tz="UTC")
    monday = pd.date_range("2026-01-12 00:00", periods=40, freq="h", tz="UTC")
    idx = pd.DatetimeIndex([friday, *monday])
    segments = split_hourly_segments(_synthetic_ohlcv(idx))
    out = pd.concat([scanner.add_indicators(segment) for segment in segments]).sort_index()

    assert (monday[0] - friday) <= pd.Timedelta(hours=80)
    assert pd.notna(out.loc[monday[0], "Return_1"])


def test_app_indicators_reset_after_weekday_gap():
    idx = pd.date_range("2026-01-05 00:00", periods=400, freq="h", tz="UTC")
    gap_pos = 100
    frame = _synthetic_ohlcv(idx.delete(gap_pos))
    out, st = _app_load_and_process_with_frame(frame)

    assert out is not None
    assert st.warnings == []
    first_after_gap = idx[gap_pos + 1]
    # 1h EMA200 は区間の先頭から200本蓄積した後に初めて有効。
    later_after_gap = idx[gap_pos + 210]
    assert first_after_gap not in out.index
    assert later_after_gap in out.index


def test_app_and_scanner_hold_when_latest_segment_is_too_short():
    idx = pd.date_range("2026-01-05 00:00", periods=320, freq="h", tz="UTC")
    frame = _synthetic_ohlcv(idx).drop(index=idx[-5])

    app_out, app_st = _app_load_and_process_with_frame(frame)
    assert app_out is None
    assert any("最新の確定1時間足" in warning for warning in app_st.warnings)

    original_download = scanner.yf.download
    try:
        scanner.yf.download = lambda *args, **kwargs: frame.copy()
        scanner_out = scanner.bars("USDJPY=X", interval="1h", period="60d")
    finally:
        scanner.yf.download = original_download
    assert scanner_out is None


def test_split_hourly_segments_preserves_weekend_and_splits_weekday_gap():
    idx = pd.DatetimeIndex([
        "2026-11-06 20:00+00:00",
        "2026-11-06 21:00+00:00",
        "2026-11-09 00:00+00:00",  # accepted weekend closure
        "2026-11-09 01:00+00:00",
        "2026-11-09 03:00+00:00",  # rejected weekday gap
        "2026-11-09 04:00+00:00",
    ])
    frame = pd.DataFrame({"Close": range(len(idx))}, index=idx)
    segments = split_hourly_segments(frame)
    assert [len(segment) for segment in segments] == [4, 2]
    assert segments[0].index[-1] == idx[3]
    assert segments[1].index[0] == idx[4]


def test_split_hourly_segments_rejects_duplicate_or_reverse_timestamps():
    import pytest

    duplicate = pd.DatetimeIndex([
        "2026-11-09 09:00+00:00", "2026-11-09 09:00+00:00"
    ])
    reverse = pd.DatetimeIndex([
        "2026-11-09 10:00+00:00", "2026-11-09 09:00+00:00"
    ])
    for index in (duplicate, reverse):
        frame = pd.DataFrame({"Close": [1.0, 2.0]}, index=index)
        with pytest.raises(ValueError):
            split_hourly_segments(frame)



def test_four_hour_continuity_accepts_regular_bars_and_weekend_closure():
    regular = pd.date_range("2026-11-09 00:00", periods=6, freq="4h", tz="UTC")
    assert has_contiguous_four_hourly_window(regular)

    weekend = pd.DatetimeIndex([
        "2026-11-06 16:00+00:00",  # Friday last complete 4h bucket
        "2026-11-09 00:00+00:00",  # Monday first complete 4h bucket
    ])
    assert (weekend[1] - weekend[0]) == pd.Timedelta(hours=56)
    assert has_contiguous_four_hourly_window(weekend)

    # A 4h bucket missing immediately after the regular weekend reopen must
    # not be hidden by a broad 80h allowance.
    missing_reopen_bucket = pd.DatetimeIndex([
        "2026-11-06 16:00+00:00",
        "2026-11-09 04:00+00:00",
    ])
    assert (missing_reopen_bucket[1] - missing_reopen_bucket[0]) == pd.Timedelta(hours=60)
    assert not has_contiguous_four_hourly_window(missing_reopen_bucket)


def test_four_hour_continuity_rejects_weekday_missing_bucket():
    index = pd.DatetimeIndex([
        "2026-11-09 00:00+00:00",
        "2026-11-09 04:00+00:00",
        "2026-11-09 12:00+00:00",
        "2026-11-09 16:00+00:00",
    ])
    assert not has_contiguous_four_hourly_window(index)
    assert not forward_four_hour_bar_gap_allowed(index[1], index[2])


def test_four_hour_continuity_rejects_duplicate_reverse_and_off_grid():
    duplicate = pd.DatetimeIndex([
        "2026-11-09 00:00+00:00", "2026-11-09 00:00+00:00"
    ])
    reverse = pd.DatetimeIndex([
        "2026-11-09 04:00+00:00", "2026-11-09 00:00+00:00"
    ])
    off_grid = pd.DatetimeIndex([
        "2026-11-09 00:00+00:00", "2026-11-09 05:00+00:00"
    ])
    assert not has_contiguous_four_hourly_window(duplicate)
    assert not has_contiguous_four_hourly_window(reverse)
    assert not has_contiguous_four_hourly_window(off_grid)


def test_split_four_hour_segments_splits_weekday_gap_but_keeps_weekend():
    index = pd.DatetimeIndex([
        "2026-11-06 16:00+00:00",
        "2026-11-09 00:00+00:00",  # accepted weekend closure
        "2026-11-09 04:00+00:00",
        "2026-11-09 12:00+00:00",  # missing 08:00 bucket
        "2026-11-09 16:00+00:00",
    ])
    frame = pd.DataFrame({"Close": range(len(index))}, index=index)
    segments = split_four_hour_segments(frame)
    assert [len(segment) for segment in segments] == [3, 2]
    assert segments[0].index[0] == index[0]
    assert segments[1].index[0] == index[3]


def test_scanner_indicators_reset_after_four_hour_weekday_gap():
    index = pd.date_range("2026-01-05 00:00", periods=80, freq="4h", tz="UTC")
    gap_pos = 24  # Friday 00:00 UTC; a weekday missing bucket
    frame = _synthetic_ohlcv(index.delete(gap_pos))
    segments = split_four_hour_segments(frame)
    out = pd.concat([
        scanner.add_indicators(segment, require_full_ema200=False)
        for segment in segments
    ]).sort_index()
    first_after_gap = index[gap_pos + 1]
    later_after_gap = index[gap_pos + 2]
    assert pd.isna(out.loc[first_after_gap, "Return_1"])
    assert pd.isna(out.loc[first_after_gap, "Return_5"])
    assert pd.notna(out.loc[later_after_gap, "Return_1"])


def test_hourly_continuity_rejects_timezone_naive_inputs():
    naive = pd.DatetimeIndex([
        "2026-11-09 09:00",
        "2026-11-09 10:00",
    ])
    assert not has_contiguous_hourly_window(naive)
    assert not forward_hourly_bar_gap_allowed(naive[0], naive[1])
    assert not scanner._forward_bar_gap_allowed(naive[0], naive[1])


def test_dst_spring_forward_is_contiguous_after_utc_normalization():
    # New York local clock skips 02:00, but the underlying UTC instants remain
    # exactly one hour apart. Production callers normalize to UTC first.
    local = pd.date_range(
        "2026-03-08 00:00", periods=5, freq="h", tz="America/New_York"
    )
    utc = local.tz_convert("UTC")
    assert list(local.hour) == [0, 1, 3, 4, 5]
    assert all(
        utc[i + 1] - utc[i] == pd.Timedelta(hours=1)
        for i in range(len(utc) - 1)
    )
    assert has_contiguous_hourly_window(utc)


def test_dst_fall_back_is_contiguous_after_utc_normalization():
    # New York local 01:00 occurs twice with different offsets; those are
    # distinct UTC instants, not duplicate bars.
    local = pd.date_range(
        "2026-11-01 00:00", periods=5, freq="h", tz="America/New_York"
    )
    utc = local.tz_convert("UTC")
    assert list(local.hour) == [0, 1, 1, 2, 3]
    assert utc.is_unique
    assert all(
        utc[i + 1] - utc[i] == pd.Timedelta(hours=1)
        for i in range(len(utc) - 1)
    )
    assert has_contiguous_hourly_window(utc)


def test_weekend_rule_uses_utc_weekday_after_source_timezone_conversion():
    local = pd.DatetimeIndex([
        "2026-11-08 08:00+09:00",  # Sunday in Tokyo, Saturday in UTC
        "2026-11-09 09:00+09:00",  # Monday in Tokyo and UTC
    ])
    utc = local.tz_convert("UTC")
    assert utc[0].weekday() == 5
    assert utc[1].weekday() == 0
    assert has_contiguous_hourly_window(utc)



def _extract_app_entry_tracking_updater():
    """Extract the production entry-tracking evaluator without running Streamlit UI."""
    import ast
    from datetime import datetime
    from pathlib import Path
    from zoneinfo import ZoneInfo

    source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    node = next(
        item for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == "update_entry_tracking_outcomes"
    )
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "np": np,
        "pd": pd,
        "datetime": datetime,
        "JST": ZoneInfo("Asia/Tokyo"),
        "has_contiguous_hourly_window": has_contiguous_hourly_window,
        "has_contiguous_four_hourly_window": has_contiguous_four_hourly_window,
        "_normalise_timestamp": lambda value: pd.Timestamp(value).isoformat(),
        "save_entry_tracking": lambda _items: None,
    }
    exec(compile(module, "app.py", "exec"), namespace)
    return namespace["update_entry_tracking_outcomes"]


def test_entry_tracking_does_not_score_timezone_naive_frame():
    updater = _extract_app_entry_tracking_updater()
    idx = pd.date_range("2026-11-09 09:00", periods=3, freq="h")
    frame = pd.DataFrame(
        {"Low": [150.0, 150.0, 150.0], "High": [150.2, 150.2, 150.2]},
        index=idx,
    )
    item = {
        "ticker": "USDJPY=X",
        "interval": "1h",
        "status": "PENDING",
        "bar_timestamp": "2026-11-09T09:00:00+00:00",
        "candidate_price": 150.1,
    }
    result = updater([item], frame, "USDJPY=X", "1h")
    assert result[0]["status"] == "PENDING"
    assert "touch_bar_timestamp" not in result[0]
    assert "evaluated_at" not in result[0]



def test_app_forecast_update_does_not_score_timezone_naive_frame():
    updater = _extract_app_forecast_updater()
    idx = pd.date_range("2026-11-09 09:00", periods=3, freq="h")
    frame = pd.DataFrame({"Close": [150.0, 150.1, 150.2]}, index=idx)
    item = {
        "ticker": "USDJPY=X",
        "interval": "1h",
        "status": "PENDING",
        "bar_timestamp": "2026-11-09T09:00:00+00:00",
        "reference_close": 150.0,
        "signal": "BUY",
        "horizon_bars": 2,
    }
    result = updater([item], frame, "USDJPY=X", "1h")
    assert result[0]["status"] == "PENDING"
    assert "evaluated_close" not in result[0]
