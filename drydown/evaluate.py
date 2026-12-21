"""Fit the GFS folds once. Score replacement forecasts with those same fits."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .features import (
    CUTOFF,
    DATA,
    FEATURES,
    KEY,
    M1,
    STATIONS,
    aggregate,
    native,
    observations,
    split,
)
from .metrics import SEED, online, report, summarize
from .prepare import checksums

RESULTS = Path("results")


def fit(train, columns):
    model = HistGradientBoostingClassifier(
        max_iter=80,
        max_leaf_nodes=7,
        min_samples_leaf=30,
        learning_rate=0.06,
        l2_regularization=2,
        early_stopping=False,
        random_state=SEED,
    )
    return model.fit(train[columns], train.event)


def score_folds(base, alternatives):
    output, online_rows, folds = [], [], []
    for site in STATIONS:
        train, test = split(base, site)
        train = train.dropna(subset=["decline"])
        folds.append(
            [
                site,
                len(train),
                train.event.sum(),
                train.date.max(),
                len(test),
                test.decline.notna().sum(),
            ]
        )
        # No verification labels enter the rolling score threshold.
        history = base[base.site == site].sort_values("date")
        predictions = test[KEY + ["vwc", "drop1", "decline", "q90", "event"]].copy()
        predictions["Trend"] = test.drop1
        predictions["Wetness"] = test.wetness
        for name, columns in FEATURES.items():
            model = fit(train, columns)
            scores = pd.Series(model.predict_proba(history[columns])[:, 1], index=history.index)
            predictions[name] = scores.loc[test.index]
            policy = online(scores)
            valid = test.dropna(subset=["decline"])
            online_rows.append(
                dict(
                    site=site,
                    model=name,
                    issued=policy.loc[test.index].sum(),
                    **summarize(valid, policy.loc[valid.index], scores.loc[valid.index]),
                )
            )
            if name == "M1":
                continue
            for label, weather in alternatives.items():
                if name == "M3" and "rain" not in weather:
                    continue
                common = test[KEY + M1].merge(weather, on=KEY, validate="one_to_one")
                if common.empty:
                    continue
                target = f"{label}_{name}"
                common[target] = model.predict_proba(common[columns])[:, 1]
                predictions = predictions.join(
                    common.set_index(KEY)[target], on=KEY, validate="one_to_one"
                )
        output.append(predictions)
    frame = pd.concat(output).dropna(subset=["decline"]).sort_values(KEY).reset_index(drop=True)
    fold_table = pd.DataFrame(
        folds,
        columns=[
            "held_out",
            "train_days",
            "train_events",
            "last_train",
            "test_scored",
            "test_verified",
        ],
    )
    return frame, pd.DataFrame(online_rows), fold_table


def native_report(frame, soil, *, baseline, directory):
    matched = frame.merge(soil, on=KEY, validate="one_to_one").sort_values(KEY)
    scores = matched[["M1", baseline, "L1", "L2"]].copy()
    ranks = scores.groupby(matched.site).rank(pct=True)
    scores["Blend"] = (ranks[baseline] + ranks.L1) / 2
    report(matched, scores, [("Blend", baseline), ("L1", baseline), ("L2", baseline)], directory)


def swap_report(frame, label, directory, *, gfs, replacement):
    columns = [f"{label}_M2", f"{label}_M3"]
    if columns[0] not in frame:
        raise ValueError(f"No matching dates for {label}")
    pairs = [(k, k.split("_")[-1]) for k in columns if k in frame]
    matched = frame.dropna(subset=[k for k, _ in pairs])
    scores = matched[["M1", *[v for _, v in pairs], *[k for k, _ in pairs]]]
    report(matched, scores, pairs, directory)
    # Compare input distributions on exactly the dates scored above.
    index = pd.MultiIndex.from_frame(matched[KEY])
    candidate = replacement.set_index(KEY).loc[index]
    reference = gfs.set_index(KEY).loc[index, candidate.columns]
    shift = pd.DataFrame(
        {
            "gfs_mean": reference.mean(),
            "replacement_mean": candidate.mean(),
            "mean_delta": (candidate - reference).mean(),
            "sd_ratio": candidate.std() / reference.std().replace(0, float("nan")),
        }
    )
    shift.to_csv(directory / "feature_shift.csv", index_label="feature", float_format="%.8g")
    return matched


def primary(frame, directory):
    pairs = [("M3", "M1"), ("M2", "M1"), ("M3", "M2"), ("M1", "Trend"), ("M1", "Wetness")]
    decisions = report(frame, frame[["Trend", "Wetness", "M1", "M2", "M3"]], pairs, directory)
    rows = []
    for site in STATIONS:
        events = frame.event & frame.site.ne(site)
        delta = (events & decisions.M3).sum() - (events & decisions.M1).sum()
        rows.append([site, events.sum(), delta, delta / events.sum()])
    pd.DataFrame(rows, columns=["omit", "events", "net_hits", "recall_delta"]).to_csv(
        directory / "leave_one_out.csv", index=False
    )
    by_site = frame.groupby("site").event.agg(["size", "sum"])
    expected = ((by_site["size"] + 5) // 10 * by_site["sum"] / by_site["size"]).sum()
    print(f"Expected hits with uniform random allocation: {expected:.2f}")


def sensor_timing(series, start, q90):
    before = series.reindex(pd.date_range(end=start, periods=25, freq="h"))
    after = series.reindex(pd.date_range(start, periods=49, freq="h"))
    at_peak = before.iloc[-1] >= before.max() if before.notna().all() else None
    if after.isna().any():
        return at_peak, None
    crossed = (after.iloc[0] - after) > max(0, q90)
    if not crossed.iloc[-1]:
        raise ValueError("Hourly endpoint disagrees with the daily label")
    return at_peak, int(crossed.argmax())


def audit_observations(gfs):
    ledger = pd.read_csv(RESULTS / "decisions.csv", parse_dates=["date"])
    hourly = pd.read_csv(DATA / "hourly.csv.gz", index_col="utc", parse_dates=["utc"])
    events = ledger.loc[
        ledger.event, KEY + ["q90", "drop1", "M1_alert", "M2_alert", "M3_alert"]
    ].copy()
    timing = [
        sensor_timing(hourly[r.site], r.date + pd.Timedelta(hours=6), r.q90)
        for r in events.itertuples()
    ]
    events["at_24h_peak"], events["first_crossing_h"] = zip(*timing, strict=True)
    events.to_csv(RESULTS / "timing.csv", index=False, float_format="%.9g")
    changed = ledger[ledger.M2_alert != ledger.M3_alert]
    gauges = pd.read_csv(DATA / "gauges.csv", parse_dates=["date"])
    audit = changed.merge(gfs[KEY + ["rain"]], on=KEY, validate="one_to_one").merge(
        gauges, on=KEY, validate="one_to_one", how="left"
    )
    audit["wet"] = audit.observed_mm.ge(1).astype("boolean").mask(audit.observed_mm.isna())
    audit["alert_only"] = audit.M3_alert.map({1: "M3", 0: "M2"})
    audit[KEY + ["alert_only", "event", "rain", "observed_mm", "wet"]].rename(
        columns={"rain": "gfs_mm"}
    ).to_csv(RESULTS / "rain_changes.csv", index=False, float_format="%.4f")


def run(*, wm_path=None, reviewed=False):
    if (DATA / "SHA256SUMS").read_text() != checksums():
        raise ValueError("Snapshot checksum mismatch")
    days, thresholds = observations()
    raw = pd.read_csv(DATA / "atmosphere.csv.gz", parse_dates=["date"])
    gfs = aggregate(raw[raw.source == "gfs"])
    valid = days.dropna(subset=M1)
    base = valid.merge(gfs, on=KEY, validate="one_to_one").sort_values(KEY)
    if wm_path:
        from .weathermesh import read

        weather, soil = read(wm_path, reviewed=reviewed)
        frame, _, _ = score_folds(base, {"WM6": weather})
        directory = Path("private/wm6")
        matched = swap_report(frame, "WM6", directory, gfs=gfs, replacement=weather)
        if soil is not None:
            native_report(matched, soil, baseline="WM6_M2", directory=directory / "soil")
        return
    aifs = aggregate(raw[raw.source == "aifs"])
    frame, policy, folds = score_folds(base, {"AIFS": aifs})
    RESULTS.mkdir(exist_ok=True)
    thresholds.to_csv(RESULTS / "thresholds.csv", index=False)
    policy.to_csv(RESULTS / "online.csv", index=False)
    folds.to_csv(RESULTS / "folds.csv", index=False)
    audit = days.loc[days.date >= CUTOFF, KEY].copy()
    audit["history_ok"] = days[M1].notna().all(axis=1)
    audit["target_ok"] = days.decline.notna()
    for name, data in [("gfs", gfs), ("aifs", aifs)]:
        audit[name] = pd.MultiIndex.from_frame(audit[KEY]).isin(pd.MultiIndex.from_frame(data[KEY]))
    audit.to_csv(RESULTS / "coverage.csv", index=False)
    primary(frame, RESULTS)
    audit_observations(gfs)
    swap_report(frame, "AIFS", RESULTS / "aifs", gfs=gfs, replacement=aifs)
    soil = native(pd.read_csv(DATA / "gfs_soil.csv", parse_dates=["date"]))
    native_report(frame, soil, baseline="M2", directory=RESULTS / "soil")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wm6", type=Path, help="Local WeatherMesh-6 Global mean export")
    parser.add_argument(
        "--reviewed-precip",
        action="store_true",
        help="Enable WM-6 precipitation only after archive quality review",
    )
    args = parser.parse_args()
    if args.reviewed_precip and not args.wm6:
        parser.error("--reviewed-precip requires --wm6")
    with threadpool_limits(limits=1):
        run(wm_path=args.wm6, reviewed=args.reviewed_precip)
