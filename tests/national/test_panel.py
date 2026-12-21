import numpy as np

from national.evaluate import trend_baseline
from national.panel import predictors


def test_drying_trend_extrapolates_forward_and_preserves_missing():
    values = np.full((1, 30, 5), 250.0)
    values[0, 18, 0] = 270
    values[0, 18, 1] = np.nan
    x, decline, initial = predictors(
        values, values, np.array([0]), np.array([20]), np.full((1, 4, 5), 0.18), np.array([0.75])
    )
    np.testing.assert_allclose(decline, [0.02])
    np.testing.assert_allclose(trend_baseline(initial, x)[0, 2, :2], [0.21, 0.25], atol=1e-6)


def test_holdout_changes_leave_local_reference_unchanged():
    from national.pack import REFERENCE
    from national.panel import reference

    rng = np.random.default_rng(23)
    v = rng.integers(0, 500, (1, len(REFERENCE), 5)).astype(float)
    weather = rng.random((1, len(REFERENCE), 2))
    stats = reference(v, weather)
    v[:, ~REFERENCE] += 100
    weather[:, ~REFERENCE] += 100
    changed = reference(v, weather)
    for a, b in zip(stats[:-1], changed[:-1]):
        np.testing.assert_array_equal(a, b)


def test_strict_threshold_and_invalid_profile():
    from types import SimpleNamespace

    from national.panel import Panel

    inputs = SimpleNamespace(
        initial=np.full((3, 5), 0.30),
        observed=np.full((3, 14, 5), 0.28),
        threshold=np.full((3, 6), 20),
        crossing=np.full(3, 0.29),
    )
    inputs.observed[1, :, 0] = 0.279
    inputs.observed[2, :, 1] = np.nan
    decline, crossing = Panel.events(inputs)
    np.testing.assert_array_equal(decline[:, 2], [0, 1, 0])
    np.testing.assert_array_equal(crossing[:, 2], [1, 1, np.nan])


def test_strict_cutoff_accounts_for_discrete_probe_precision():
    from national.inference import boundary

    np.testing.assert_allclose(boundary(0.3, np.array([20, 20.9, 21])), [0.2795, 0.2795, 0.2785])
