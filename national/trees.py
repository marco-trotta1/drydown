"""Direct probability models and fixed process baselines."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .panel import DEPTH_MM, SEED, STEPS


def tree(regression=False):
    cls = HistGradientBoostingRegressor if regression else HistGradientBoostingClassifier
    return cls(
        max_iter=100,
        max_leaf_nodes=15,
        learning_rate=0.07,
        min_samples_leaf=50,
        l2_regularization=2,
        early_stopping=False,
        random_state=SEED,
    )


def features(history, weather):
    p, t = weather[:, :, 0], weather[:, :, 1]
    return np.column_stack([history, p.sum(1), p.max(1), t.mean(1), t.max(1), t.min(1), p, t])


def fixed_bucket(initial, weather):
    """Route saturation overflow down. Apply a temperature demand to the surface."""
    water = initial * DEPTH_MM
    states = []
    for step in weather.transpose(1, 0, 2):
        excess = step[:, 0]
        for d, thickness in enumerate(DEPTH_MM):
            water[:, d] += excess
            excess = np.maximum(water[:, d] - 0.4 * thickness, 0)
            water[:, d] -= excess
        demand = np.clip(0.075 * (step[:, 1] + 5), 0, 4)
        water[:, 0] = np.maximum(water[:, 0] - demand, 0)
        states.append(water / DEPTH_MM)
    return np.stack(states, axis=1)


def models(panel, labels, rows):
    scores = {k: np.full((len(panel.site), 6), np.nan, dtype="f4") for k in ["history", "weather"]}
    continuous = np.full((len(panel.site), 6, 5), np.nan, dtype="f4")
    cutoffs = []
    for j, step in enumerate(STEPS):
        y = labels[:, j]
        history = np.column_stack([panel.history, panel.threshold[:, j]])
        inputs = features(history, panel.forecast[:, : step + 1])
        for region, train, val, test in panel.folds():
            valid = train[np.isfinite(y[train])]
            for name, x in [("history", history), ("weather", inputs)]:
                clf = tree().fit(x[valid], y[valid])
                scores[name][test, j] = clf.predict_proba(x[test])[:, 1]
                eligible = val[np.isfinite(panel.threshold[val, j])]
                cutoff = np.quantile(clf.predict_proba(x[eligible])[:, 1], 0.90)
                cutoffs.append(
                    {
                        "region": region,
                        "step": step,
                        "model": name,
                        "cutoff": cutoff,
                        "n_train": len(valid),
                        "n_validation": len(eligible),
                    }
                )
            delta = panel.observed[train, step, 0] - panel.initial[train, 0]
            ok = np.isfinite(delta)
            model = tree(regression=True).fit(inputs[train[ok]], delta[ok])
            continuous[test, j, 0] = np.clip(
                panel.initial[test, 0] + model.predict(inputs[test]), 0, 1
            )
    return {k: v[rows] for k, v in scores.items()}, continuous[rows], cutoffs
