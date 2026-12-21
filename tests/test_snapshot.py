"""Independent checks of the inputs and published decision ledger."""

import numpy as np
import pandas as pd

from drydown.features import DATA, KEY, aggregate
from drydown.prepare import checksums
from drydown.weathermesh import RAIN, SOIL, SOLAR, read, template


def test_included_snapshot():
    assert (DATA / "SHA256SUMS").read_text() == checksums()
    runs = pd.read_csv(DATA / "runs.csv")
    assert not runs.duplicated(["source", *KEY]).any()
    assert len(runs) == (1461 + 365) * 5
    atmos = pd.read_csv(DATA / "atmosphere.csv.gz")
    assert len(atmos) == 8 * runs.status.eq("ok").sum()
    soil = pd.read_csv(DATA / "gfs_soil.csv")
    assert len(soil) == 365 * 5 * 2
    assert not soil.duplicated(KEY + ["lead_h"]).any()
    assert (soil.groupby("site")[["layer1", "layer2"]].std() > 0).all().all()
    assert (
        runs.query("status == 'ok'")
        .groupby("site")[["grid_lon", "grid_lat"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )


def test_real_gfs_as_wm6_export(tmp_path):
    # This fixture exercises the interface. It contains no WindBorne observations.
    blank = template()
    raw = pd.read_csv(DATA / "atmosphere.csv.gz", parse_dates=["date"])
    gfs = raw[(raw.source == "gfs") & (raw.date >= "2025-04-01")]
    blank["date"] = pd.to_datetime(blank.initialization_time, utc=True).dt.tz_localize(None)
    blank["lead_h"] = ((blank.forecast_hour + 5) // 6).clip(lower=2) * 6
    x = blank.merge(gfs, on=KEY + ["lead_h"], validate="many_to_one")
    x["temperature_2m"] = x.temp_c + 273.15
    x["dewpoint_2m"] = x.dew_c + 273.15
    x["wind_speed_10m"] = x.wind_ms
    x[SOLAR] = x.solar_mj_m2 * 1e6 / 2
    x[RAIN] = x.rain_mm / 2
    x[SOIL[0]], x[SOIL[1]] = 0.24, 0.19
    path = tmp_path / "transfer.csv"
    x[template().columns].to_csv(path, index=False)
    weather, soil = read(path, reviewed=True)
    pd.testing.assert_frame_equal(weather, aggregate(gfs), atol=1e-10, rtol=0)
    np.testing.assert_allclose(soil[["L1", "L2"]], 0, atol=1e-12)


def test_published_forecasts_and_counts():
    truth = pd.read_csv(DATA / "uscrn.csv", parse_dates=["date"]).set_index(KEY).vwc
    decisions = pd.read_csv("results/decisions.csv", parse_dates=["date"])
    assert not decisions.duplicated(KEY).any()
    now = pd.MultiIndex.from_frame(decisions[KEY])
    future = pd.MultiIndex.from_arrays([decisions.site, decisions.date + pd.Timedelta(days=2)])
    drops = np.rint(1000 * (truth.reindex(now).to_numpy() - truth.reindex(future).to_numpy()))
    np.testing.assert_array_equal(drops, decisions.decline)
    np.testing.assert_array_equal(drops > np.maximum(0, decisions.q90), decisions.event)
    totals = pd.read_csv("results/metrics.csv").query("site == 'all'").set_index("model")
    for name in totals.index:
        alert = decisions[f"{name}_alert"]
        for site, group in decisions.groupby("site"):
            assert alert[group.index].sum() == int(0.1 * len(group) + 0.5)
        assert totals.at[name, "hits"] == (decisions.event & alert.eq(1)).sum()


def test_archive_against_independent_grib_cells():
    """Spot-check against original NOAA files. The API rounds its stored fields."""
    steps = pd.read_csv(DATA / "atmosphere.csv.gz")
    gfs = steps[steps.source == "gfs"].set_index(["date", "lead_h", "site"])
    # NOAA GFS 00Z pgrb2 0.25°, station order OR AZ KS OH SC.
    # TMP/DPT at 2 m, DSWRF six-hour mean, APCP six-hour total.
    reference = {
        ("2022-04-01", 24): [
            [13.9045, 26.9045, 14.1045, 1.4045, 15.6045],
            [5.95, -3.65, 3.15, -3.55, 4.35],
            [695.536, 799.5521, 532.384, 285.6, 521.984],
            [0, 0, 0, 0.1875, 0],
        ],
        ("2022-07-13", 18): [
            [19.4801, 36.5801, 29.18, 25.4801, 31.5801],
            [11.6272, 12.2272, 15.8272, 16.2272, 21.4272],
            [325.264, 443.088, 581.712, 708.304, 482.592],
            [0, 0, 0, 0.125, 0.125],
        ],
        ("2023-01-05", 12): [
            [5.3125, 10.3924, -2.0476, 0.7825, 11.4025],
            [4.35, -0.75, -4.95, -0.85, 8.15],
            [0, 0, 0, 0, 0],
            [0.625, 0, 0, 0, 0],
        ],
    }
    for (day, lead), truth in reference.items():
        observed = gfs.loc[[(day, lead, site) for site in ["OR", "AZ", "KS", "OH", "SC"]]]
        values = [
            observed.temp_c,
            observed.dew_c,
            observed.solar_mj_m2 * 1e6 / 21600,
            observed.rain_mm,
        ]
        # Allow archive quantization and extra error from converting humidity to dew point.
        for computed, expected, tolerance in zip(values, truth, [0.1, 0.5, 2, 0.001], strict=True):
            np.testing.assert_allclose(computed, expected, atol=tolerance, rtol=0)
