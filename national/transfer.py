"""Compare weather sources through a frozen downstream distribution on matched dates."""

import numpy as np
import torch

from .evaluate import OUT
from .inference import neural
from .metrics import alerts, difference, encode, interval, reliability, save, summary
from .panel import build, meteorology


def weather_tests(panel, idx):
    base = panel.forecast[idx, :4]
    observed = panel.future[idx, :4]
    climate = np.tile(panel.climate[idx], (1, 2, 1))
    recent = np.tile(panel.recent[idx], (1, 2, 1))
    yield (
        "diagnostic",
        {
            "hres": base,
            "climate": climate,
            "recent": recent,
            "climate_rain": replace(base, climate, 0),
            "climate_temp": replace(base, climate, 1),
            "observed": observed,
            "observed_rain": replace(base, observed, 0),
            "observed_temp": replace(base, observed, 1),
        },
    )
    for name in ("gencast", "ai2022", "ensemble"):
        dates = panel.date[idx]
        names = {
            "gencast": ["hres_endpoint", "gencast"],
            "ai2022": ["graphcast", "wn2"],
            "ensemble": ["gfs", "gefs", "graphcast", "wn2"],
        }[name]
        forecasts = {key: meteorology(key, panel.site[idx], dates) for key in names}
        if name == "ensemble":
            forecasts["gefs_mean"] = forecasts["gefs"].mean(1)
        yield name, {"hres": base, **forecasts}


def replace(base, alternate, variable):
    result = base.copy()
    result[..., variable] = alternate[..., variable]
    return result


def matched(panel, idx, events, group, forecasts, kind):
    ok = np.logical_and.reduce(
        [np.isfinite(x.reshape(len(idx), -1)).all(1) for x in forecasts.values()]
    )
    idx = idx[ok]
    if not len(idx):
        raise ValueError(f"No common dates for {group}")
    site = panel.site[idx]
    date = panel.date[idx]
    truth = panel.future[idx, :4]
    y = events[idx, 2]
    keys = encode(site, date)
    scores = []
    curves = []
    for name, x in forecasts.items():
        forcing = x[ok]
        pred = neural(panel, idx, forcing, kind)
        prob = pred.drop[:, 2]
        flags = alerts(keys, prob, date=date)
        if name == "hres":
            reference = flags
            baseline = prob
        if name == "gefs_mean":
            avg = flags
            prob_avg = prob
        raw = forcing.mean(1) if forcing.ndim == 4 else forcing
        rain = raw[:, :, 0].sum(1) - truth[:, :, 0].sum(1)
        temp = raw[:, :, 1].mean(1) - truth[:, :, 1].mean(1)
        if name == "hres":
            base_error = np.abs(rain)
        complete = np.isfinite(rain)
        rain_gain = base_error[complete] - np.abs(rain[complete])
        low, high = interval(rain_gain, np.ones(len(rain_gain)), site[complete])
        info = {
            "group": group,
            "model": kind,
            "source": name,
            "dates": date.nunique(),
            "sites": len(np.unique(site)),
        }
        curves.extend(dict(**info, **b) for b in reliability(y, prob))
        scores.append(
            dict(
                **info,
                reference="hres",
                rain_n=np.isfinite(rain).sum(),
                rain_gain=rain_gain.mean(),
                rain_lower=low,
                rain_upper=high,
                temp_n=np.isfinite(temp).sum(),
                rain_mae=np.nanmean(np.abs(rain)),
                temp_mae=np.nanmean(np.abs(temp)),
                soil_mae=np.mean(np.abs(pred.vwc[:, 2, 0] - panel.observed[idx, 3, 0])),
                **summary(y, flags, prob),
                **compare(y, flags, reference, prob, baseline, site, date),
            )
        )
        if name == "gefs":
            member = flags
            prob_member = prob
    if group == "ensemble":
        scores.append(
            dict(
                group=group,
                model=kind,
                source="gefs",
                reference="gefs_mean",
                dates=date.nunique(),
                sites=len(np.unique(site)),
                **summary(y, member, prob_member),
                **compare(y, member, avg, prob_member, prob_avg, site, date),
            )
        )
    return scores, curves


def compare(y, flags, reference, prob, baseline, site, date):
    gain = (baseline - y) ** 2 - (prob - y) ** 2
    low, high = interval(gain, np.ones(len(y)), site)
    a, b = interval(gain, np.ones(len(y)), date.to_period("M").asi8)
    return dict(
        **difference(y, flags, reference, site, date),
        brier_gain=gain.mean(),
        brier_low=low,
        brier_high=high,
        brier_month_low=a,
        brier_month_high=b,
    )


def run(panel):
    events, _ = panel.events()
    idx = np.where((panel.date.year >= 2020) & np.isfinite(events[:, 2]))[0]
    rows = []
    curves = []
    for group, forecasts in weather_tests(panel, idx):
        for kind in ["balance", "residual"]:
            scores, bins = matched(panel, idx, events, group, forecasts, kind)
            rows.extend(scores)
            curves.extend(bins)
    save(rows, OUT / "transfer.csv")
    save(curves, OUT / "transfer_reliability.csv")


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(build())
