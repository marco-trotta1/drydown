"""Transfer the national folds to the five pilot sites and the WM-6 test calendar."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from drydown.features import CUTOFF, DATA, END, KEY, STATIONS, observations
from drydown.metrics import select
from drydown.weathermesh import extract

from .inference import boundary, predict
from .metrics import save, summary
from .pack import EDGES, aggregate
from .panel import encode_history
from .train import SEEDS, restore

INPUT = DATA / "national" / "pilot.npz"


def pack():
    """Keep only pre-decision samples and pre-2022 seasonal medians."""
    histories = []
    medians = []
    dates = pd.date_range(CUTOFF, pd.Timestamp(END), inclusive="left") + pd.Timedelta(hours=6)
    for name, wban, *_ in STATIONS.values():
        paths = [
            Path(f"cache/CRNH0203-{year}-{name}.txt") for year in [*range(2016, 2022), 2025, 2026]
        ]
        raw = pd.concat(
            [
                pd.read_csv(
                    p,
                    sep=r"\s+",
                    header=None,
                    usecols=[0, 1, 2, *range(28, 38)],
                    dtype={0: str, 1: str, 2: str},
                )
                for p in paths
            ]
        )
        if not (raw[0] == wban).all():
            raise ValueError("Wrong pilot station")
        raw.index = pd.to_datetime(raw[1] + raw[2], format="%Y%m%d%H%M")
        m = raw.loc[:, 28:32]
        valid = m.where(m.ge(0) & m.le(1) & (raw.loc[:, 33:37].to_numpy() > 0))
        histories.append(
            np.stack(
                [
                    valid.reindex(dates - pd.Timedelta(hours=h)).values
                    for h in (0, 6, 12, 24, 48, 168)
                ],
                axis=1,
            )
        )
        ref = valid[(valid.index.year < 2022) & (valid.index.hour == 6)]
        medians.append(ref.groupby(ref.index.month % 12 // 3).median().fillna(0.25).to_numpy())
    np.savez_compressed(
        INPUT, history=np.array(histories, dtype="f4"), median=np.array(medians, dtype="f4")
    )


def intervals(raw, index):
    keyed = raw.set_index(KEY + ["lead_h"], verify_integrity=True)
    leads = np.arange(12, 55, 6)
    positions = pd.MultiIndex.from_arrays(
        [index.get_level_values(k).repeat(8) for k in KEY] + [np.tile(leads, len(index))],
        names=KEY + ["lead_h"],
    )
    values = keyed.reindex(positions)
    return aggregate(
        *(values[k].to_numpy(dtype="f4").reshape(-1, 8) for k in ["rain_mm", "temp_c"])
    )


def run(path=None, reviewed=False):
    torch.set_num_threads(1)
    raw = pd.read_csv(DATA / "atmosphere.csv.gz", parse_dates=["date"])
    days, _ = observations()
    days = days[days.date >= CUTOFF].dropna(subset=["vwc", "decline", "wetness"]).sort_values(KEY)
    index = pd.MultiIndex.from_frame(days[KEY])
    dates = pd.DatetimeIndex(days.date)
    key = pd.Index(STATIONS.keys()).get_indexer(days.site)
    with np.load(INPUT) as source:
        hist = source["history"][key, (dates - CUTOFF).days]
        typical = source["median"][key, dates.month % 12 // 3]
    np.testing.assert_allclose(hist[:, 0, 0], days.vwc, atol=1e-6)
    x, _, _ = encode_history(hist, typical, days.wetness.to_numpy(), dates)
    regions = np.searchsorted(EDGES, [STATIONS[k][3] for k in days.site], side="right")
    cutoff = boundary(days.vwc, days.q90).to_numpy()
    sources = {name: intervals(raw[raw.source == name], index) for name in ["gfs", "aifs"]}
    if path:
        six, _ = extract(path, reviewed=reviewed)
        if not reviewed:
            six = six.merge(
                raw[raw.source == "gfs"][KEY + ["lead_h", "rain_mm"]],
                on=KEY + ["lead_h"],
                validate="one_to_one",
            )
        sources["wm6" if reviewed else "wm6_temp_gfs_rain"] = intervals(six, index)
    ok = np.isfinite(np.stack(list(sources.values()))).all(axis=(0, 2, 3))
    if not ok.any():
        raise ValueError("No common pilot dates")
    out = Path("private/wm6") if path else Path("results/national")
    out.mkdir(exist_ok=True, parents=True)
    results = []
    ledger = days.loc[ok, KEY + ["event"]].reset_index(drop=True)
    for kind in ["balance", "residual", "sensors"]:
        for name, w in sources.items():
            if kind == "sensors" and name != "gfs":
                continue
            p = np.full(len(days), np.nan)
            for region in np.unique(regions[ok]):
                ix = (regions == region) & ok
                nets = [restore(kind, region, s) for s in SEEDS]
                result = predict(
                    nets,
                    x[ix],
                    w[ix],
                    np.repeat(cutoff[ix, None], 6, axis=1),
                    np.full(ix.sum(), np.nan),
                )
                p[ix] = result.drop[:, 2]
            if not np.isfinite(p[ok]).all():
                raise ValueError("Missing probabilities")
            flag = select(pd.Series(p[ok]), ledger.site).to_numpy()
            ledger[kind + "_" + name] = p[ok]
            results.append(
                dict(model=kind, source=name, **summary(ledger.event.to_numpy(), flag, p[ok]))
            )
    save(results, out / "external.csv")
    ledger.to_csv(out / "external_scores.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--wm6", type=Path)
    parser.add_argument("--reviewed-precip", action="store_true")
    args = parser.parse_args()
    if args.pack:
        pack()
    else:
        run(args.wm6, args.reviewed_precip)
