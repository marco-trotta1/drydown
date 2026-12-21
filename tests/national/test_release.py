"""Reconstruct the primary endpoint from the archived probes without the scorer."""

import numpy as np
import pandas as pd

from national.pack import CLOCK, DATA, sites
from national.panel import build
from national.snapshot import verify

OUT = "results/national/"


def test_national_snapshot_and_split_boundaries():
    verify()
    panel = build()
    test_counts = np.zeros(len(panel.date))
    for region, train, val, test in panel.folds():
        assert set(panel.site[train]).isdisjoint(panel.site[test])
        assert set(panel.site[val]).isdisjoint(panel.site[test])
        assert (panel.region[test] == region).all()
        assert panel.date[train].max() + pd.Timedelta(days=7) < panel.date[val].min()
        assert panel.date[val].max() + pd.Timedelta(days=7) < panel.date[test].min()
        test_counts[test] += 1
    np.testing.assert_array_equal(test_counts, panel.date.year >= 2020)


def test_reconstruct_every_decision():
    rows = pd.read_csv(OUT + "ledger.csv.gz", parse_dates=["date"])
    assert not rows.duplicated(["site", "date"]).any()
    with np.load(DATA / "observations.npz") as data:
        values = data["vwc"][:, :, 0]
    station = pd.Index(sites().site).get_indexer(rows.site)
    start = CLOCK.get_indexer(rows.date + pd.Timedelta(hours=12))
    assert station.min() >= 0 and start.min() >= 0
    drop = values[station, start] - values[station, start + 4]
    np.testing.assert_array_equal(rows.event, drop > rows.threshold_ticks)
    table = pd.read_csv(OUT + "decline.csv").query("hours == 48 and budget == .1")
    for row in table.itertuples():
        flag = rows[row.model + "_alert"]
        totals = flag.groupby([rows.site, rows.date.dt.year]).agg(["size", "sum"])
        np.testing.assert_array_equal(totals["sum"], (totals["size"] + 5) // 10)
        assert flag.sum() == row.warnings
        assert (rows.event * flag).sum() == row.hits
        assert rows.event.sum() == row.events


def test_matched_transfer_denominators():
    frame = pd.read_csv(OUT + "transfer.csv")
    assert (
        (frame.groupby(["model", "group"])[["days", "events", "warnings"]].nunique() == 1)
        .all()
        .all()
    )
    assert (frame.query("group=='ensemble'").dates == 24).all()
    with np.load(DATA / "gefs.npz") as gefs:
        assert gefs["weather"].shape[1:] == (24, 31, 4, 2)
        assert np.isfinite(gefs["weather"]).all()


def test_exploratory_refits_and_switch_counts_match_primary():
    primary = pd.read_csv(OUT + "decline.csv").query("hours==48 and budget==.1").set_index("model")
    followup = pd.read_csv(OUT + "followup.csv").query("group=='ablation'").set_index("source")
    changes = pd.read_csv(OUT + "changes.csv")
    for name, label in [("history", "history"), ("weather", "both")]:
        for field in ["days", "events", "warnings", "hits"]:
            assert primary.loc[name, field] == followup.loc[label, field]
        chosen = changes[changes[name] == 1]
        assert chosen.days.sum() == primary.loc[name, "warnings"]
        assert chosen.hits.sum() == primary.loc[name, "hits"]
    assert changes.days.sum() == primary.loc["history", "days"]


def test_calibration_bins_account_for_every_prediction():
    counts = (
        pd.read_csv(OUT + "decline_reliability.csv")
        .groupby(["model", "hours"])[["events", "days"]]
        .sum()
    )
    scored = (
        pd.read_csv(OUT + "decline.csv")
        .query("budget==0.1")
        .dropna(subset=["brier"])
        .set_index(["model", "hours"])
    )
    pd.testing.assert_frame_equal(counts, scored[["events", "days"]].sort_index())
