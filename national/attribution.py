"""Attribute differences between two forecasts to five groups of inputs on the pilot."""

import argparse
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from drydown.evaluate import fit
from drydown.features import DATA, KEY, M1, M2, M3, STATIONS, aggregate, observations, split
from drydown.metrics import select
from drydown.weathermesh import read

GROUPS = {
    "temperature": ["mean_temp", "max_temp"],
    "dew_point": ["mean_dew"],
    "wind": ["mean_wind"],
    "solar": ["energy"],
    "rain": ["rain"],
}


def attribute(values, n):
    """Average each incremental change over all possible replacement orders."""
    contributions = []
    for j in range(n):
        terms = []
        for subset in values:
            if subset[j]:
                continue
            new = (*subset[:j], 1, *subset[j + 1 :])
            terms.append((values[new] - values[subset]) / (n * comb(n - 1, sum(subset))))
        contributions.append(np.sum(terms, axis=0))
    return np.stack(contributions)


def run(wm_path=None, reviewed=False):
    days, _ = observations()
    raw = pd.read_csv(DATA / "atmosphere.csv.gz", parse_dates=["date"])
    gfs = aggregate(raw[raw.source == "gfs"])
    base = days.dropna(subset=M1).merge(gfs, on=KEY, validate="one_to_one").sort_values(KEY)
    alternative = (
        read(wm_path, reviewed=reviewed)[0] if wm_path else aggregate(raw[raw.source == "aifs"])
    )
    groups = {key: cols for key, cols in GROUPS.items() if set(cols) <= set(alternative)}
    features = M3 if "rain" in groups else M2
    masks = list(product((0, 1), repeat=len(groups)))
    results = {key: np.zeros(3) for key in masks}
    count = 0
    for site in STATIONS:
        train, test = split(base, site)
        common = test.dropna(subset=["decline"]).merge(
            alternative, on=KEY, validate="one_to_one", suffixes=("", "_alt")
        )
        if common.empty:
            continue
        count += len(common)
        model = fit(train.dropna(subset=["decline"]), features)
        for mask in masks:
            x = common[features].copy()
            for use, cols in zip(mask, groups.values()):
                if use:
                    for col in cols:
                        x[col] = common[col + "_alt"]
            p = pd.Series(model.predict_proba(x)[:, 1])
            flag = select(p, common.site)
            results[mask] += [common.event[flag].sum(), ((common.event - p) ** 2).sum(), flag.sum()]
    if not count:
        raise ValueError("No overlapping dates")
    out = Path("private/wm6") if wm_path else Path("results/aifs")
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for mask, (hits, error, alerts) in results.items():
        name = "+".join(g for g, use in zip(groups, mask) if use)
        rows.append([name or "gfs", count, int(alerts), int(hits), error / count])
    pd.DataFrame(rows, columns=["replaced", "days", "warnings", "hits", "brier"]).to_csv(
        out / "combinations.csv", index=False
    )
    delta = attribute(results, len(groups))
    np.testing.assert_allclose(delta.sum(0), results[masks[-1]] - results[masks[0]], atol=1e-9)
    pd.DataFrame(
        {"variable": list(groups), "hits_change": delta[:, 0], "brier_change": delta[:, 1] / count}
    ).to_csv(out / "attribution.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wm6", type=Path)
    parser.add_argument("--reviewed-precip", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.wm6, args.reviewed_precip)
