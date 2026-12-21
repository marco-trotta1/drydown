"""Post hoc checks. Vary the block length and reselect alerts inside each draw."""

import numpy as np
import pandas as pd

from .features import CUTOFF
from .metrics import blocks, quota


def reselect(frame, model, weights):
    hits = np.zeros(len(weights), dtype=int)
    for _, site in frame.groupby("site"):
        order = site.sort_values([model + "_score", "date"], ascending=[False, True])
        counts = weights[:, (order.date - CUTOFF).dt.days]
        budget = quota(counts.sum(axis=1))[:, None]
        spent = np.minimum(counts.cumsum(axis=1), budget)
        selected = np.diff(spent, prepend=0, axis=1)
        hits += selected @ order.event.to_numpy(dtype=int)
    return hits


def sensitivity(frame, directory):
    rows = []
    day = (frame.date - CUTOFF).dt.days
    for length in (7, 14, 28):
        weights = blocks(length=length)
        daily = weights[:, day[frame.event]]
        total = daily.sum(axis=1)
        for method in ("fixed", "reselect"):
            hits = {}
            for model in ("M1", "M2", "M3", "Wetness"):
                if method == "fixed":
                    hits[model] = daily @ frame.loc[frame.event, model + "_alert"].to_numpy()
                else:
                    hits[model] = reselect(frame, model, weights)
            for ref in ("M1", "Wetness", "M2"):
                difference = hits["M3"] - hits[ref]
                samples = difference[total > 0] / total[total > 0]
                low, high = np.quantile(samples, [0.025, 0.975])
                rows.append([length, method, "M3", ref, low, high])
    pd.DataFrame(rows, columns=["block_days", "alerts", "model", "ref", "low", "high"]).to_csv(
        directory / "sensitivity.csv", index=False, float_format="%.9g"
    )

    omitted = []
    weights = blocks()
    for site in sorted(frame.site.unique()):
        events = frame[frame.event & frame.site.ne(site)]
        counts = weights[:, day.loc[events.index]]
        totals = counts.sum(axis=1)
        for ref in ("M1", "Wetness"):
            delta = events.M3_alert - events[ref + "_alert"]
            gains = counts @ delta.to_numpy()
            low, high = np.quantile(gains[totals > 0] / totals[totals > 0], [0.025, 0.975])
            omitted.append([site, ref, len(events), delta.sum(), delta.mean(), low, high])
    pd.DataFrame(
        omitted, columns=["omit", "reference", "events", "net_hits", "recall_delta", "low", "high"]
    ).to_csv(directory / "leave_one_out.csv", index=False, float_format="%.9g")
