"""Check the surface trace after all model decisions. No hourly future enters a predictor."""

import numpy as np
import pandas as pd

from .metrics import save
from .pack import DATA, ORIGIN, sites


def trace_stats(windows, threshold):
    """Each row runs from hour -24 to hour +48, inclusive."""
    before = windows[:, :25]
    after = windows[:, 25:]
    now = before[:, -1]
    delta = now[:, None] - after
    peak = before.max(1) == now
    steady = peak & (np.ptp(before, axis=1) <= 3)

    def first(mask):
        return np.where(
            mask.any(1) & np.isfinite(after).all(1), np.argmax(mask, axis=1) + 1, np.nan
        )

    crossing = first(delta > threshold[:, None])
    onset = first((delta[:, :-1] >= 3) & (delta[:, 1:] >= 3))
    return peak, steady, crossing, onset


def run(out):
    df = pd.read_csv(out / "ledger.csv.gz", parse_dates=["date"])
    idx = pd.Index(sites().site).get_indexer(df.site)
    if idx.min() < 0:
        raise ValueError("Missing station in the hourly audit")
    hour = ((df.date + pd.Timedelta(hours=12) - ORIGIN) / pd.Timedelta(hours=1)).to_numpy(dtype=int)
    with np.load(DATA / "observations.npz") as archive:
        windows = archive["trace"][idx[:, None], hour[:, None] + np.arange(-24, 49)]
    np.testing.assert_allclose(windows[:, [24, -1]] / 1000, df[["initial", "final"]], atol=1e-6)
    peak, steady, cross, onset = trace_stats(windows, df.threshold_ticks.to_numpy())
    np.testing.assert_array_equal(df.high_24h, peak)
    rows = []
    for label, mask in [
        ("all", np.ones(len(df), dtype=bool)),
        ("high", peak),
        ("stable_high", steady),
        ("high_no_rain", peak & (df.gauge_mm < 1)),
    ]:
        for model in ["history", "weather", "wetness", "balance", "residual"]:
            warned = mask & df[model + "_alert"].astype(bool)
            events = mask & df.event.astype(bool)
            hits = events & warned
            row = {
                "subset": label,
                "model": model,
                "days": mask.sum(),
                "events": events.sum(),
                "warnings": warned.sum(),
                "hits": hits.sum(),
            }
            for metric, values in [("threshold", cross), ("sustained", onset)]:
                valid = values[hits & np.isfinite(values)]
                row[metric + "_n"] = len(valid)
                if len(valid):
                    row[metric + "_q25"], row[metric + "_median"], row[metric + "_q75"] = (
                        np.quantile(valid, [0.25, 0.5, 0.75])
                    )
            rows.append(row)
    save(rows, out / "timing.csv")
