# Score WeatherMesh-6 Global

**No WindBorne data or credentials ship with Drydown.** The adapter accepts a station extract of the global ensemble mean.
Treat WM-6 results as hindcasts. The adapter cannot certify historical availability or model training cutoffs.
The public test with AIFS exercises the replacement path. The GFS soil experiment exercises both native layers.

## Request

1. Run `uv run --frozen python -m drydown.weathermesh` to generate `private/wm6_template.csv`.
2. Check [archived initialization times](https://api.windbornesystems.com/models/version_1/availability/archived-initialization-times/) for the 00 UTC cycles from April 2025 through March 2026.
3. Extract [WM-6 Global gridded forecasts](https://api.windbornesystems.com/models/version_1/outputs/gridded-forecast/) at the five grid cells in the template.
4. Keep the ensemble means. Use the native three-hour steps. Remove entire unavailable cycles for the affected station.
5. Save the filled rows as `private/mean.csv`. Keep all exports inside the ignored `private/` directory.

A full extract contains 1,825 site cycles and 31,025 rows. The grid coordinates refer to cell centers.
Use the nearest cell, without interpolation or elevation correction. Do not substitute another cycle or use the latest forecast.
The adapter checks coordinates when supplied. The exporter must verify the model, statistic, field definitions and archive revision.

| Column | Unit or format | Required leads |
|---|---|---|
| `site` | OR, AZ, KS, OH, SC | All |
| `initialization_time` | e.g. `2025-04-01T00:00:00Z` | All |
| `forecast_hour` | Hours from initialization | 6, 9, …, 54 |
| `grid_lat`, `grid_lon` | Degrees north and east | Optional pair |
| `temperature_2m`, `dewpoint_2m` | K | 9, 12, …, 54 |
| `wind_speed_10m` | m/s | 9, 12, …, 54 |
| `solar_radiation_downwards_3h` | J/m² over previous 3 h | 9, 12, …, 54 |
| `total_precipitation_3h` | mm over previous 3 h | Optional, 9, 12, …, 54 |
| `soil_moisture_level_1`, `soil_moisture_level_2` | m³/m³ | Optional pair at 6 and 54 |

The +6 row is optional without soil data. The first accumulation ends at +9. Do not include the accumulation ending at +6.
Use downward solar energy. Direct beam and net flux describe different quantities.
Use the mean of the native wind speed field. The speed of the mean wind vector can differ.

Record the model version, last training date, input cutoff and delivery time for each cycle.
A historical rerun can use observations or model weights that were unavailable at decision time.
For an operational comparison, verify training ended before April 2025 and all required fields arrived by 06 UTC.
Exclude unverified cycles from that comparison. Keep them only for a labeled hindcast analysis.

## Run

```sh
uv run --frozen python -m drydown.evaluate --wm6 private/mean.csv
```

The default compares M2 with GFS M2 on the same dates. M1 is the common sensor reference.
Drydown fits the GFS classifiers once per fold and changes only the test inputs.
This measures transfer through a fixed downstream model. A provider-specific fit needs a separate training period.

**Review precipitation first.** WindBorne documents [unphysical precipitation hot spots in the historical archive](https://api.windbornesystems.com/models/about-our-models/weathermesh-6/).
Use a corrected export or a reviewed mask. Remove affected cycles for both models through the shared date filter.
Only then run the command with `--reviewed-precip` to add M3. The flag records your choice of inputs in the output columns.
It cannot detect an unphysical storm. Keep the archive version and exclusion list with the private results.

Check `private/wm6/feature_shift.csv` for scale changes before interpreting scores.
The standard deviation ratio divides the replacement spread by the GFS spread across matched rows.
An ensemble mean can smooth extremes. A unit error can change every tree split.
Drydown rejects negative inputs for speed and energy, implausible temperatures and station solar peaks below 1 W/m².
These checks cannot prove units. Confirm precipitation in mm, especially for exports that use metres.

Read `private/wm6/recall.csv` for paired differences and intervals. Use `decisions.csv` to inspect changes by date.
Each run overwrites these tables. Keep separate copies when the coverage changes.
If soil fields are present, `private/wm6/soil/` also reports the following scores.

- **L1 and L2** rank the native decline in each layer. This requires no fitting.
- **Blend** averages the within-station percentile ranks of WM-6 M2 and L1 with equal weight.
  Compare it with WM-6 M2 to isolate the added land signal. A forecast layer represents a volume, unlike a probe at one depth.

Check the counts before comparing results. A missing day can change the ranking cutoff.
Do not compare a partial WM-6 run with the full-year headline.
Use `uv run --frozen pytest -q tests/test_weathermesh.py` to check the interface without credentials.

## Additional comparisons

Use the same export for two further tests. Keep the precipitation flag consistent across all commands.

```sh
uv run --frozen --extra national python -m national.attribution --wm6 private/mean.csv
uv run --frozen --extra national python -m national.external --wm6 private/mean.csv
```

The first command changes one group of fields at a time in the frozen pilot trees.
It evaluates all 16 combinations for M2 or 32 combinations for M3 after precipitation review.
Each combination receives the same stations, dates and warning count.
`private/wm6/attribution.csv` reports the average marginal change across every replacement order.
Contributions sum to the overall difference in hits and Brier score.
A hybrid forecast can contain inconsistent fields. These contributions describe the scoring function. They do not establish a physical cause.

The second command uses the national neural models with no further training.
It selects the model that excludes the longitude band of each pilot station.
It evaluates the five pilot stations on the same 06 UTC decisions as the trees.
This changes both the forecast clock and the spatial resolution from training.
Read `private/wm6/external.csv` and `private/wm6/external_scores.csv`.
By default, the adapter combines WeatherMesh temperature with GFS precipitation.
Add `--reviewed-precip` only after review to replace both fields.
An ensemble mean cannot recover member trajectories. The separate GEFS test assesses this choice using real members.
