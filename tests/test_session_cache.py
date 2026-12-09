import numpy as np
import pandas as pd

from fxbot.sessions import NY, _hours, session_labels, window_mask


def test_hours_cache_reuses_only_the_same_immutable_index():
    idx = pd.date_range("2026-03-07", periods=96, freq="h", tz="UTC")
    first = _hours(idx)
    second = _hours(idx)
    assert first is second
    assert not first.flags.writeable

    other = pd.date_range("2026-03-07", periods=96, freq="h", tz="UTC")
    third = _hours(other)
    assert third is not first
    np.testing.assert_array_equal(third, first)


def test_cached_hours_preserve_new_york_dst_and_session_labels():
    idx = pd.date_range("2026-03-08 05:00", periods=8, freq="h", tz="UTC")
    ny = idx.tz_convert(NY)
    expected = ny.hour + ny.minute / 60.0
    np.testing.assert_array_equal(_hours(idx), expected)

    expected_london = (expected >= 2.0) & (expected < 5.0)
    np.testing.assert_array_equal(window_mask(idx, "London KZ"), expected_london)
    labels = session_labels(idx)
    assert len(labels) == len(idx)
    assert labels[0] == "London KZ"
