from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from drydown.archive import DEW, RAIN, RH, SOLAR, STATIONS, TEST
from drydown.features import CUTOFF, observations, split, station_days
from drydown.metrics import blocks, online, select, summarize
from drydown.prepare import atmospheric
from drydown.soil import byte_range


def test_gap_and_future_values_cannot_change_predictors_or_calibration():
    from drydown.features import M1

    dates = pd.date_range("2016-01-01", "2025-05-31")
    raw = pd.DataFrame({"date": dates, "soil_c": 15, "vwc": 0.25})
    raw = raw[raw.date != "2025-04-11"].copy()
    raw.loc[raw.date == "2025-04-22", "soil_c"] = -1
    before, table = station_days(raw, "OR")
    assert np.isnan(before.loc["2025-04-09", "decline"])
    assert np.isnan(before.loc["2025-04-12", "drop1"])
    assert np.isnan(before.loc["2025-04-20", "decline"])
    assert not before.loc["2025-04-01", "event"]
    raw.loc[raw.date > CUTOFF, "vwc"] = 0.20
    after, new_table = station_days(raw, "OR")
    assert after.loc["2025-04-01", "event"]
    assert new_table == table
    pd.testing.assert_frame_equal(before.loc[:CUTOFF, M1], after.loc[:CUTOFF, M1])


def test_folds_hold_out_both_site_and_future():
    days, thresholds = observations()
    assert len(thresholds) == 20
    assert thresholds.pairs.min() >= 100
    for site in STATIONS:
        train, test = split(days, site)
        assert set(train.site).isdisjoint(test.site)
        assert train.date.max() + timedelta(days=2) < test.date.min() == CUTOFF


def test_budget_and_ties_are_local_to_the_station():
    rng = np.random.default_rng(42)
    for n in range(1, 370, 7):
        sites = pd.Series(["AZ"] * n + ["OH"] * 23)
        scores = pd.Series(rng.integers(0, 4, len(sites)))
        selected = select(scores, sites)
        for _, group in scores.groupby(sites):
            winners = group.sort_values(ascending=False, kind="stable").index[
                : int(len(group) / 10 + 0.5)
            ]
            assert set(winners) == set(group[selected].index)


def test_online_is_prefix_invariant():
    scores = pd.Series(np.arange(150))
    assert online(scores).sum() == 60
    prefix = online(scores[:110])
    scores.iloc[110:] = -1000
    pd.testing.assert_series_equal(prefix, online(scores)[:110])


def test_episode_accounting_and_pretrend():
    frame = pd.DataFrame(
        {
            "site": ["AZ"] * 3 + ["OH"],
            "date": pd.to_datetime(["2025-05-01", "2025-05-02", "2025-05-04", "2025-05-05"]),
            "event": [True] * 4,
            "drop1": [1, 0, -1, 1],
        }
    )
    row = summarize(frame, pd.Series([True, True, False, True]), pd.Series([1, 1, 0, 1]))
    assert (row["hits"], row["episodes_hit"], row["episodes"]) == (3, 2, 3)
    assert (row["flat_or_wetter_hits"], row["flat_or_wetter_events"]) == (1, 2)


def test_resamples_share_a_calendar():
    weights = blocks(draws=20)
    assert (weights.sum(axis=1) == 365).all()
    np.testing.assert_array_equal(weights, blocks(draws=20))


@pytest.mark.parametrize("source,step", [("aifs", 6), ("gfs", 1)])
def test_provider_intervals(source, step):
    hours = np.arange(0, 55, step)
    series = {
        "temperature_2m": 20,
        RH: 100,
        DEW: 20,
        "wind_u_10m": 3,
        "wind_v_10m": 4,
        SOLAR: 100,
        RAIN: 1 / 3600,
    }
    values = {k: np.full(len(hours), v, dtype=float) for k, v in series.items()}
    values[SOLAR][hours % 6 != 0] = 999
    values[RAIN][hours <= 6] = 999
    run = {
        "initTime": f"{TEST}T00:00:00Z",
        "leadTimeHours": hours,
        "data": values,
        "validTimes": pd.Timestamp(TEST, tz="UTC") + pd.to_timedelta(hours, unit="h"),
    }
    np.testing.assert_allclose(atmospheric(source, run), np.tile([20, 20, 5, 2.16, 6], (8, 1)))
    run["validTimes"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="axis"):
        atmospheric(source, run)


def test_soil_range_uses_total_water_and_exact_lead():
    index = "1:10:d=2025040100:SOILW:0-0.1 m below ground:6 hour fcst:\n2:19:d=2025040100:SOILL:"
    assert byte_range(index, stamp="20250401", lead=6, layer="0-0.1") == (10, 18)
    with pytest.raises(ValueError):
        byte_range(index, stamp="20250401", lead=54, layer="0-0.1")


def test_swapping_forecasts_keeps_gfs_scores_and_budget_on_common_rows(tmp_path):
    from threadpoolctl import threadpool_limits

    from drydown.evaluate import score_folds, swap_report
    from drydown.features import M3

    rng = np.random.default_rng(42)
    rows = pd.MultiIndex.from_product(
        [list(STATIONS), pd.date_range("2024-10-01", "2025-05-31")], names=["site", "date"]
    ).to_frame(index=False)
    for name in M3:
        rows[name] = rng.normal(size=len(rows))
    rows["decline"] = rng.normal(size=len(rows))
    rows["q90"] = 1
    rows["event"] = rows.decline > rows.q90
    alt = rows.loc[rows.date > CUTOFF, ["site", "date", *M3[7:]]]
    with threadpool_limits(limits=1):
        frame, _, _ = score_folds(rows, {"SAME": alt})
    assert frame[["M1", "M2", "M3"]].notna().all().all()
    matched = swap_report(frame, "SAME", tmp_path)
    assert len(matched) == len(alt)
    for name in ("M2", "M3"):
        np.testing.assert_array_equal(matched[name], matched[f"SAME_{name}"])
    results = pd.read_csv(tmp_path / "recall.csv")
    assert results.loc[results.reference != "absolute", "gained"].sum() == 0
