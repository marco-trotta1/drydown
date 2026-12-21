"""Post hoc tests of the rain explanation, including alerts without later verification."""

import numpy as np
import pandas as pd

from .evaluate import OUT, issued
from .metrics import alerts, difference, encode, save, summary
from .panel import build


def run():
    df = pd.read_csv(OUT / "ledger.csv.gz", parse_dates=["date"])
    changes = []
    for (before, after), group in df.groupby(["history_alert", "weather_alert"]):
        false = group[group.event == 0]
        changes.append(
            {
                "history": before,
                "weather": after,
                "days": len(group),
                "hits": group.event.sum(),
                "median_forecast_mm": group.forecast_mm.median(),
                "false_alarms": len(false) if before or after else 0,
                "negatives_with_gauge": false.gauge_mm.notna().sum(),
                "wet_negatives": (false.gauge_mm >= 1).sum(),
            }
        )
    save(changes, OUT / "changes.csv")
    date = pd.DatetimeIndex(df.date)
    site = pd.factorize(df.site)[0]
    y = df.event.to_numpy()
    result = []
    for model in ["history", "wetness"]:
        score = df[model].to_numpy()
        # Rank forecast totals under 1 mm first. Preserve order within each group.
        priority = score + 2 * (df.forecast_mm.to_numpy() < 1)
        flag = alerts(encode(site, date), priority, date=date)
        for ref in [model, "weather"]:
            result.append(
                dict(
                    model=model,
                    reference=ref,
                    **summary(y, flag),
                    **difference(y, flag, df[ref + "_alert"].to_numpy(), site, date),
                )
            )
    save(result, OUT / "priority.csv")
    panel = build()
    score = panel.wetness + 2 * (panel.forecast[:, :4, 0].sum(1) < 1)
    cutoff = np.full(len(score), np.nan)
    eligible = np.isfinite(panel.threshold[:, 2])
    for _, _, val, test in panel.folds():
        cutoff[test] = np.quantile(score[val[eligible[val]]], 0.9)
    take = eligible & (panel.date.year >= 2020)
    y = panel.events()[0][take, 2]
    policies = []
    for policy, limit in [("rank", None), ("fixed", cutoff[take])]:
        policies.append(
            dict(policy=policy, **issued(panel.site[take], panel.date[take], score[take], y, limit))
        )
    save(policies, OUT / "priority_issuance.csv")


if __name__ == "__main__":
    run()
