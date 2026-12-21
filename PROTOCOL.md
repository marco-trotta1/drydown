# Drydown · evaluation plan

This plan precedes model fitting and score inspection. It is a local design record, not an external registration.

## Question

At 06 UTC, can atmospheric forecasts identify more rapid declines over the next 48 hours than the sensor record alone?
The primary contrast is GFS M3 minus M1 in pooled recall at a fixed alert budget.
M2 isolates the contribution of weather variables other than precipitation. Compare M3 with M2 to isolate the precipitation feature.

## Observations

Use NOAA USCRN hourly observations at 5 cm. Select one station per region for geographic spread and sensor availability.
We screen missingness, including in the test year, before selection. We do not screen for model skill.

| Site | Station | WBAN | Latitude | Longitude |
|---|---|---|---:|---:|
| OR | Corvallis 10 SSW | 04236 | 44.42 | -123.33 |
| AZ | Tucson 11 W | 53131 | 32.24 | -111.17 |
| KS | Manhattan 6 SSW | 53974 | 39.10 | -96.61 |
| OH | Wooster 3 SSE | 54856 | 40.76 | -81.91 |
| SC | Blackville 3 W | 63826 | 33.36 | -81.33 |

Use only the hour ending at 06 UTC. Assume that a local sensor can provide this reading at decision time.
Reject missing moisture, values outside [0, 1] and soil temperatures at or below 0 °C.
Apply these rules at the required timestamps. Do not interpolate across gaps.
Use exact calendar lags of 1, 2 and 7 days. Use integer thousandths of m³/m³ to compare declines.

Compute the linear 90th percentile of 48-hour declines for each site and meteorological season from 2016 through 2021.
Both endpoints must fall in this period. Assign the season by start date (DJF, MAM, JJA, SON).
Require at least 100 historical pairs per group. A decline must strictly exceed the threshold and be positive.
Use the same history to derive local wetness ranks. Each held-out site needs historical observations for local calibration.

## Forecasts and splits

Use the nearest 0.25° cell and one 00 UTC run per date. Allow six hours for delivery.
The target starts at lead +6 and ends at +54. Sample instantaneous fields at +12, +18, …, +54 hours.
Integrate precipitation and downward shortwave over the eight preceding six-hour intervals.
Use the archive's rate intervals. Do not sum overlapping GFS solar averages.
Use a common time grid for GFS, AIFS Single and WM-6 Global.

Fit on starts from 1 April 2022 through 29 March 2025. Exclude training targets that touch the test period.
Test on starts from 1 April 2025 through 31 March 2026. Include the two April 2026 verification dates.
For each site, train only on the other four. Keep the same complete cases across the three primary models.
Do not use site IDs, coordinates or future observations as predictors.

## Models and scores

Fit one histogram gradient boosting classifier per feature set and fold.
Fix 80 iterations, 7 leaves, at least 30 samples per leaf, learning rate 0.06, L2 penalty 2 and seed 42.
Disable early stopping. Do not tune on the test year.

- Trend ranks the prior 24-hour decline. Constant persistence has no ranking information. Report the expected hits from random selection.
- M1 uses moisture, local wetness rank, 1-, 2- and 7-day changes, and annual sine and cosine terms.
- M2 adds mean and maximum temperature, mean dew point, mean wind speed and incident solar energy.
- M3 adds total forecast precipitation.

Rank scores within each test station. Spend one alert per ten eligible days, rounded to the nearest integer per station, halves up.
Break ties by earlier date. This is a retrospective ranking test. It requires the full score distribution.
Report daily hits, recall, precision, average precision and the paired change in recall.
Use 5,000 paired circular 14-day block resamples of the test calendar with seed 42.
Resample the same dates across sites and models. Hold decisions fixed. Report percentile intervals at 2.5% and 97.5%.
These intervals condition on the sites, fitted models and selected warnings.

## Secondary checks

- Report recall on event starts with no net decline over the prior 24 hours. Keep all alerts fixed.
- Combine consecutive positive start dates at each site. Count a run once if an alert hits a positive date.
- Check an online rule against the prior 90 eligible scores for each station. Report its actual alert count.
- Show paired gains and losses by station. Check sensitivity to removing each station from the pooled score.
- Swap in AIFS Single at inference. Restrict both providers to identical dates and recompute both budgets.
- Freeze the same GFS fits for WM-6. Use the ensemble mean. Exclude suspect precipitation unless reviewed.
- Rank each native soil layer by its forecast decline from +6 to +54. Also average the M2 and layer 1 percentile ranks.
  This tests incremental value without fitting on the WM-6 test year.

All secondary analyses are exploratory. A daily hit need not imply a new drying episode, plant stress or economic value.

## Additional checks fixed during data collection

Before inspecting scores, we add three checks.

1. Rank by current wetness within the historical station and season. This checks whether drainage after wetting explains most of the skill.
2. Run the native soil experiment on GFS layers 0 to 10 cm and 10 to 40 cm.
   Use the same rank blend as the WM-6 experiment. Compare both blends with their own M2.
3. Audit changed alerts between M2 and M3 against NOAA gauge totals. Use at least 1 mm as the wet-window definition.
   Require all 48 hourly totals. Keep gauge observations outside the training and scoring pipeline.
   Changing the feature set changes the fitted trees. These counts describe associations and cannot identify a causal effect.

## Review checks before scoring

Average precision uses within-station percentile ranks before pooling. A change in the score scale of one fold cannot change the pooled ranking.
Separate flat readings from wetting in the prior-day check. Measure changes in input distributions on matched provider dates.

The stricter timing check uses the hourly record only after scoring.
For each positive start, require all 25 hourly readings from −24 through 0 to test for a current 24-hour maximum.
Count ties as maxima at the sensor's reported precision. A recent wetting pulse can still explain such an event.
For complete future windows, report the first hour when the decline from the starting reading strictly exceeds the same threshold.
This measures lead to a threshold crossing. It cannot determine when drying begins, or when a separate sensor algorithm would alert.

## Sensitivity analyses added after inspection

The wetness rule outscored M1. Compare M3 with wetness and omit each station from the pooled test in turn.
Keep the trained folds fixed. Use the original paired interval for these additional contrasts.
Repeat the interval calculation with 7-, 14- and 28-day blocks.
Compare fixed alerts with a new selection on each sampled calendar. Keep the original scores and break ties by original date.
Repeat dates with their bootstrap multiplicity. Apply each station's quota to its resampled count.
These checks are exploratory. They do not change the original contrast, model fits or primary result.
