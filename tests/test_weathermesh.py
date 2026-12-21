import numpy as np
import pandas as pd
import pytest

from drydown.weathermesh import RAIN, SOIL, SOLAR, read


@pytest.fixture
def cycle():
    return pd.DataFrame(
        {
            "site": "KS",
            "initialization_time": "2025-04-01T00:00:00Z",
            "forecast_hour": range(6, 55, 3),
            "temperature_2m": 293.15,
            "dewpoint_2m": 283.15,
            "wind_speed_10m": 3.0,
            SOLAR: 1e6,
            RAIN: 1.5,
            SOIL[0]: np.linspace(0.2, 0.17, 17),
            SOIL[1]: 0.33,
        }
    )


def test_wm_pairing_and_precipitation_gate(cycle, tmp_path):
    cycle.loc[cycle.forecast_hour == 6, [RAIN, SOLAR]] = 1000
    cycle.loc[cycle.forecast_hour % 6 != 0, "temperature_2m"] = 310
    path = tmp_path / "mean.csv"
    cycle.sample(frac=1, random_state=42).to_csv(path, index=False)
    weather, soil = read(path)
    assert "rain" not in weather
    np.testing.assert_allclose(weather.iloc[0, 2:].astype(float), [20, 20, 10, 3, 16])
    np.testing.assert_allclose(soil.iloc[0, 2:].astype(float), [0.03, 0], atol=1e-12)
    checked, _ = read(path, reviewed=True)
    assert checked.rain.iloc[0] == pytest.approx(24)
    cycle.drop(columns=SOIL + [RAIN]).iloc[1:].to_csv(path, index=False)
    dry, soil = read(path)
    pd.testing.assert_frame_equal(dry, weather)
    assert soil is None


@pytest.mark.parametrize(
    "defect", ["duplicate", "gap", "cycle", "unit", "site", "soil", "nan", "bad_date"]
)
def test_invalid_exports_fail(cycle, tmp_path, defect):
    path = tmp_path / "bad.csv"
    if defect == "duplicate":
        cycle = pd.concat([cycle, cycle.tail(1)])
    elif defect == "gap":
        cycle = cycle.drop(3)
    elif defect == "cycle":
        cycle.initialization_time = "2025-04-01T12:00:00Z"
    elif defect == "bad_date":
        cycle.initialization_time = "2024-04-01T00:00:00Z"
    elif defect == "unit":
        cycle.temperature_2m = 25
    elif defect == "site":
        cycle.site = "XX"
    elif defect == "soil":
        cycle.loc[0, SOIL[0]] = np.nan
    elif defect == "nan":
        cycle.loc[3, SOLAR] = np.nan
    cycle.to_csv(path, index=False)
    with pytest.raises(ValueError):
        read(path)


def test_flux_mistaken_for_accumulated_solar(cycle, tmp_path):
    path = tmp_path / "wrong_units.csv"
    cycle[SOLAR] = 750
    cycle.to_csv(path, index=False)
    with pytest.raises(ValueError, match="solar"):
        read(path)
