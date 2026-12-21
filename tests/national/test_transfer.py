from itertools import product

import numpy as np
import torch

from national.attribution import attribute
from national.inference import predict
from national.model import Column


def test_all_replacement_orders_allocate_interactions_equally():
    values = {key: 2 * key[0] + key[1] * key[2] for key in product([0, 1], repeat=3)}
    np.testing.assert_allclose(attribute(values, 3), [2, 0.5, 0.5])


def test_mixture_averages_probabilities_not_weather():
    torch.manual_seed(23)
    nets = [Column(73, "balance"), Column(73, "balance")]
    rng = np.random.default_rng(1)
    x = rng.random((12, 73)).astype("f4")
    weather = rng.random((12, 5, 4, 2)).astype("f4") * 20
    threshold = np.repeat(x[:, 8, None] / 4, 6, axis=1)
    mixture = predict(nets, x, weather, threshold, x[:, 0])
    separate = [predict(nets, x, w, threshold, x[:, 0]).drop for w in weather.transpose(1, 0, 2, 3)]
    np.testing.assert_allclose(mixture.drop, np.mean(separate, axis=0), atol=1e-6)
    assert np.isnan(mixture.drop[:, 3:]).all()


def test_repeat_identical_members_preserves_probabilities():
    torch.manual_seed(45)
    nets = [Column(73, "residual")]
    rng = np.random.default_rng(109)
    x = rng.random((16, 73)).astype("f4")
    w = rng.random((16, 4, 2)).astype("f4")
    cutoff = x[:, :6]
    p = predict(nets, x, w, cutoff, x[:, 2])
    m = predict(nets, x, np.repeat(w[:, None], 31, axis=1), cutoff, x[:, 2])
    np.testing.assert_allclose(p.drop, m.drop, atol=1e-6)
