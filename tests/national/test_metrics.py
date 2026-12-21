import numpy as np
import pandas as pd

from national.metrics import alerts, episodes, interval
from national.pack import aggregate


def test_rank_quota_ties():
    rng = np.random.default_rng(722)
    groups = rng.integers(0, 100, 3048)
    scores = rng.integers(0, 7, len(groups))
    for rate in [0.05, 0.1, 0.2]:
        flag = alerts(groups, scores, rate)
        for g in np.unique(groups):
            indices = np.where(groups == g)[0]
            n = int(len(indices) * rate + 0.5)
            best = sorted(indices, key=lambda i: (-scores[i], i))[:n]
            np.testing.assert_array_equal(np.flatnonzero(flag & (groups == g)), sorted(best))


def test_episodes_do_not_bridge_a_gap_or_station():
    d = pd.to_datetime(["2021-01-01", "2021-01-02", "2021-01-04", "2021-01-05"])
    assert episodes(
        np.ones(4), np.array([False, True, False, True]), np.array([1, 1, 1, 2]), d
    ) == (3, 2)


def test_bootstrap_preserves_pairs():
    n = np.arange(1, 100)
    np.testing.assert_allclose(interval(n, n, n // 5), [1, 1])


def test_weather_convention():
    p = np.array([[1, 2, 4, 8]])
    np.testing.assert_allclose(aggregate(p, 2 * p), [[[3, 3], [12, 12]]])


def test_spend_an_alert_even_when_future_verification_is_missing():
    from national.evaluate import issued

    day = pd.date_range("2020-02-01", periods=10)
    result = issued(np.zeros(10), day, np.arange(10), np.r_[1.0, np.zeros(8), np.nan])
    assert result["issued"] == 1 and result["unverified"] == 1
    assert result["hits"] == 0 and result["opportunities"] == 10


def test_stable_ties_with_shuffled_dates():
    date = pd.to_datetime(["2021-01-02", "2021-01-01"])
    flag = alerts(np.zeros(2), np.ones(2), 0.5, date=date)
    np.testing.assert_array_equal(flag, [False, True])
