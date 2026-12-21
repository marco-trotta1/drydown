"""A five-layer water budget and a matched residual model. All fluxes are mm per 12 h."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .panel import DEPTH_MM


class Budget(NamedTuple):
    store: torch.Tensor
    evaporation: torch.Tensor
    discharge: torch.Tensor


def balance(store, rain, gates, thickness, *, coupled=True):
    """Bound each removal by available storage. Excess above unit porosity exits."""
    captured = rain * gates[:, :1].sigmoid()
    wet = store + F.pad(captured, (0, 4))
    evaporation = torch.minimum(wet, 4 * gates[:, 1:6].sigmoid())
    available = wet - evaporation
    drain = available * gates[:, 6:11].sigmoid()
    next_store = available - drain
    if coupled:
        next_store = next_store + F.pad(drain[:, :4], (1, 0))
        outflow = drain[:, 4:]
    else:
        outflow = drain.sum(1, keepdim=True)
    spill = (next_store - thickness).relu()
    discharge = rain - captured + outflow + spill.sum(1, keepdim=True)
    return Budget(torch.minimum(next_store, thickness), evaporation.sum(1, keepdim=True), discharge)


KINDS = ("balance", "uncoupled", "residual", "sensors")


class Column(nn.Module):
    def __init__(self, inputs, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError("Unknown column")
        self.kind = kind
        self.register_buffer("thickness", torch.tensor(DEPTH_MM))
        self.encoder = nn.Sequential(nn.Linear(inputs, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU())
        self.step = nn.Sequential(nn.Linear(24 + 5 + 3, 32), nn.SiLU(), nn.Linear(32, 17))
        with torch.no_grad():
            self.step[-1].bias.zero_()
            self.step[-1].weight.mul_(0.1)
            if kind in ("balance", "uncoupled"):
                self.step[-1].bias[:11] = torch.tensor([1, -2, -3, -4, -5, -6, -4, -5, -6, -7, -8])

    def forward(self, history, weather):
        encoding = self.encoder(history)
        vwc = history[:, 8:13] / 4
        means = []
        scales = []
        for j, forcing in enumerate(weather.unbind(1)):
            rain, temp = forcing.split(1, dim=1)
            if self.kind == "sensors":
                rain, temp = torch.zeros_like(rain), torch.zeros_like(temp)
            time = torch.full_like(rain, (j + 1) / 14)
            hidden = self.step(
                torch.cat([encoding, 4 * vwc, torch.log1p(rain), temp / 20, time], dim=1)
            )
            if self.kind in ("balance", "uncoupled"):
                state = balance(
                    vwc * self.thickness,
                    rain,
                    hidden,
                    self.thickness,
                    coupled=self.kind == "balance",
                )
                vwc = state.store / self.thickness
            else:
                # Use both five-vector outputs and the shared gate in the free update.
                increment = hidden[:, 1:6] - hidden[:, 6:11] + hidden[:, :1]
                vwc = torch.clamp(vwc + 0.02 * increment, min=0, max=1)
            shallow = (vwc[:, :2].sum(1, keepdim=True) + 2 * vwc[:, 2:3]) / 4
            means.append(torch.cat([vwc, shallow], dim=1))
            scales.append(0.00025 + 0.01 * F.softplus(hidden[:, 11:]))
        return torch.stack(means, 1), torch.stack(scales, 1)


def crps(mean, scale, observed):
    """Logistic CRPS. Score each available level, lead and shallow profile."""
    mask = observed.isfinite()
    error = (mean - observed.nan_to_num()).abs()
    loss = error + scale * (2 * F.softplus(-error / scale) - 1)
    return (loss * mask).sum() / mask.sum().clamp_min(1)
