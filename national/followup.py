"""Exploratory 48-hour input ablations and frozen swaps through the primary trees."""

import numpy as np
from threadpoolctl import threadpool_limits

from .evaluate import OUT
from .metrics import alerts, encode, save, summary
from .panel import build
from .transfer import compare, weather_tests
from .trees import features, tree


def input_sets(history, w):
    p, t = w[:, :, 0], w[:, :, 1]
    return {
        "history": history,
        "temperature": np.column_stack([history, t.mean(1), t.max(1), t.min(1), t]),
        "rain": np.column_stack([history, p.sum(1), p.max(1), p]),
        "both": features(history, w),
    }


def score(panel, idx, y, group, probabilities):
    site, date = panel.site[idx], panel.date[idx]
    groups = encode(site, date)
    ref = "history" if group == "ablation" else "hres"
    flags = {k: alerts(groups, p, date=date) for k, p in probabilities.items()}
    for name, p in probabilities.items():
        refs = [ref, "gefs_mean"] if name == "gefs" else [ref]
        for reference in refs:
            yield dict(
                group=group,
                source=name,
                reference=reference,
                dates=date.nunique(),
                **summary(y, flags[name], p),
                **compare(
                    y, flags[name], flags[reference], p, probabilities[reference], site, date
                ),
            )


def run(panel):
    y = panel.events()[0][:, 2]
    test = np.flatnonzero((panel.date.year >= 2020) & np.isfinite(y))
    history = np.column_stack([panel.history, panel.threshold[:, 2]])
    inputs = input_sets(history, panel.forecast[:, :4])
    scores = {k: np.empty(len(test), dtype="f4") for k in inputs}
    frozen = {}
    for region, tr, _, _ in panel.folds():
        take = panel.region[test] == region
        train = tr[np.isfinite(y[tr])]
        for name, x in inputs.items():
            clf = tree().fit(x[train], y[train])
            scores[name][take] = clf.predict_proba(x[test[take]])[:, 1]
            if name == "both":
                frozen[region] = clf
    rows = list(score(panel, test, y[test], "ablation", scores))
    for group, forecasts in weather_tests(panel, test):
        ok = np.logical_and.reduce(
            [np.isfinite(x.reshape(len(test), -1)).all(1) for x in forecasts.values()]
        )
        idx = test[ok]
        probabilities = {}
        for name, w in forecasts.items():
            weather = w[ok]
            if weather.ndim == 3:
                weather = weather[:, None]
            members = weather.shape[1]
            p = np.empty(len(idx), dtype="f4")
            for region, clf in frozen.items():
                take = panel.region[idx] == region
                x = features(
                    np.repeat(history[idx[take]], members, axis=0), weather[take].reshape(-1, 4, 2)
                )
                p[take] = clf.predict_proba(x)[:, 1].reshape(-1, members).mean(1)
            probabilities[name] = p
        np.testing.assert_array_equal(probabilities["hres"], scores["both"][ok])
        rows.extend(score(panel, idx, y[idx], group, probabilities))
    save(rows, OUT / "followup.csv")


if __name__ == "__main__":
    with threadpool_limits(1):
        run(build())
