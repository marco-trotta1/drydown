"""Forecast distributions from individual seeds or member and seed mixtures."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import expit

from .panel import STEPS
from .train import SEEDS, restore


@dataclass
class Prediction:
    vwc: np.ndarray
    drop: np.ndarray
    crossing: np.ndarray

    @classmethod
    def empty(cls, n):
        return cls(
            *(
                np.full((n, 6, d), np.nan, dtype="f4").squeeze(-1)
                if d == 1
                else np.full((n, 6, d), np.nan, dtype="f4")
                for d in [5, 1, 1]
            )
        )


def boundary(initial, threshold):
    """Place the CDF cutoff halfway between the last negative and first positive tick."""
    return initial - (np.floor(threshold) + 0.5) / 1000


@torch.inference_mode()
def predict(nets, history, weather, cutoff, crossing):
    """Average CDF values across all seeds and members before scoring."""
    steps = np.where(STEPS < weather.shape[-2])[0]
    output = Prediction.empty(len(history))
    if weather.ndim == 3:
        weather = weather[:, None]
    members = weather.shape[1]
    batch = max(1, 4096 // members)
    for start in range(0, len(history), batch):
        idx = slice(start, start + batch)
        x = torch.from_numpy(np.repeat(history[idx], members, axis=0))
        w = torch.from_numpy(np.ascontiguousarray(weather[idx]).reshape(-1, weather.shape[-2], 2))
        loc = []
        scale = []
        for net in nets:
            m, s = net(x, w)
            loc.append(m.numpy()[:, STEPS[steps]].reshape(-1, members, len(steps), 6))
            scale.append(s.numpy()[:, STEPS[steps]].reshape(-1, members, len(steps), 6))
        mu, sigma = np.concatenate(loc, axis=1), np.concatenate(scale, axis=1)
        output.vwc[idx, steps] = mu[..., :5].mean(1)
        limits = cutoff[idx, : len(steps), None].transpose(0, 2, 1)
        output.drop[idx, steps] = expit((limits - mu[..., 0]) / sigma[..., 0]).mean(1)
        output.crossing[idx, steps] = expit(
            (crossing[idx, None, None] - mu[..., 5]) / sigma[..., 5]
        ).mean(1)
    return output


def neural(panel, rows, weather, kind="balance", seeds=SEEDS):
    pred = Prediction.empty(len(rows))
    ok = np.isfinite(weather.reshape(len(rows), -1)).all(axis=1)
    for region in range(5):
        take = (panel.region[rows] == region) & ok
        idx = rows[take]
        if not len(idx):
            continue
        nets = [restore(kind, region, seed) for seed in seeds]
        result = predict(
            nets,
            panel.history[idx],
            weather[take],
            boundary(panel.initial[idx, 0, None], panel.threshold[idx]),
            panel.crossing[idx],
        )
        pred.vwc[take], pred.drop[take], pred.crossing[take] = (
            result.vwc,
            result.drop,
            result.crossing,
        )
    return pred
