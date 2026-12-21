import numpy as np
import pytest
import torch

from national.model import Column, balance, crps
from national.panel import DEPTH_MM


@pytest.mark.parametrize("coupled", [True, False])
def test_random_budget_closes(coupled):
    rng = torch.Generator().manual_seed(135)
    thickness = torch.tensor(DEPTH_MM, dtype=torch.float64)
    x = torch.rand((4096, 5), generator=rng, dtype=torch.float64) * thickness
    rain = torch.rand((4096, 1), generator=rng, dtype=torch.float64) * 500
    gates = torch.randn((4096, 11), generator=rng, dtype=torch.float64) * 10
    step = balance(x, rain, gates, thickness, coupled=coupled)
    assert (step.store >= 0).all() and (step.store <= thickness).all()
    assert (step.discharge >= 0).all() and (step.evaporation >= 0).all()
    # Double precision sums less than 1500 mm.
    torch.testing.assert_close(
        x.sum(1, keepdim=True) + rain,
        step.store.sum(1, keepdim=True) + step.discharge + step.evaporation,
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize("kind", ["balance", "residual", "uncoupled", "sensors"])
def test_no_future_forcing_or_label_leakage(kind):
    torch.manual_seed(1)
    x = torch.rand(5, 73)
    w = torch.rand(5, 14, 2)
    net = Column(x.shape[1], kind)
    pred, scale = net(x, w)
    w2 = w.clone()
    w2[:, 4:] += 20
    alt, s = net(x, w2)
    torch.testing.assert_close(pred[:, :4], alt[:, :4])
    torch.testing.assert_close(scale[:, :4], s[:, :4])
    if kind == "sensors":
        torch.testing.assert_close(pred, alt)
    y = torch.rand_like(pred)
    y[0] = np.nan
    loss = crps(pred, scale, y)
    torch.testing.assert_close(loss, crps(pred[1:], scale[1:], y[1:]))
    loss.backward()
    assert all(p.grad.isfinite().all() for p in net.parameters())
