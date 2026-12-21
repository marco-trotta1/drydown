# National experiment · evaluation plan

I fix these choices before the first national model fit. The [five-site pilot](PROTOCOL.md) is a separate experiment.
This document records the design. It does not constitute independent preregistration.

## Primary question

Does a forecast of precipitation and temperature improve the ranking of rapid 48-hour declines at 5 cm?
Compare boosted trees with and without ECMWF HRES. Score the same days in both arms.
The primary statistic is the difference in pooled recall at a 10% alert budget.
Also compare each arm with local wetness and the last 24-hour decline.

Use observations at 12 UTC and a 00 UTC forecast from the same date.
Use the forecast intervals that start at 12 UTC. Do not use rain before the decision in the forecast total.
The operational clock assumes prompt observations and a 12-hour allowance for delivery.
No archive verifies ingestion latency. This is a retrospective ranking exercise.

## Freeze the splits

- Take contiguous US stations in NOAA USCRN hourly data that retain their file name through 2022.
- Use only 2012 through 2015 to estimate local reference distributions. Use DJF, MAM, JJA and SON at the start date.
- Require 60 valid pairs per station, season and lead for a rapid decline threshold. Retain stations with a valid 48-hour season.
- Exclude missing moisture and observations with missing or nonpositive soil temperature at that depth. Do not interpolate verification data.
- Split at longitudes 115°W, 103°W, 95°W and 84°W. Hold out one entire band per fold.
- Fit on 2016 through 2018. Reserve 2019 for calibration or model selection. Use only the other four bands for both.
- Predict 2020 through 2022 in the excluded band. Require the entire seven-day horizon to stay inside each time split.
- No model receives a station identifier. This tests transfer to sites with local climatology and recent sensors. It does not test ungauged sites.

## Endpoints

Use the signed decrease from the current reading to the end of the horizon.
A rapid decline strictly exceeds the local 90th percentile of signed decreases and is positive.
Use 12, 24, 48, 72, 120 and 168 hours. Use the same definition at each lead.
Score continuous forecasts separately at 5, 10, 20, 50 and 100 cm.
The secondary crossing starts at or above the local seasonal 20th percentile of shallow storage and ends below it.
Weight 5, 10 and 20 cm by 1/4, 1/4 and 1/2. This proxy has no crop-specific stress threshold.

Rank within each station and year. Round the number of warnings to the nearest integer, with half up.
Break ties by earlier date. Report 5%, 10% and 20% budgets.
Also test a fixed score cutoff from 2019. Report the resulting alert rate.
Resample entire stations in pairs for 95% percentile intervals, conditional on the fitted models and these years.
Resample shared calendar blocks as a second sensitivity check. Show variation across the five folds and three years.
Report the season, reference precipitation, observed rain below 1 mm and the subset at a 24-hour moisture high.
These are descriptive slices. No future measurement enters a deployable model.

## Mechanism and transfer

Compare persistence, trend, a fixed bucket, trees, an unconstrained neural residual and a neural water balance.
Use the same sensor inputs for both neural architectures.
Test the effect of removing weather or vertical transfer. Report Brier scores, reliability and continuous errors.
Conservation is a constraint on the estimated column. It does not identify true fluxes.

Freeze the downstream model. Replace the weather with seasonal averages, repeated recent weather or observed future weather.
Swap temperature and rain separately. Treat future observations as diagnostic inputs only.
Compare GraphCast and WeatherNext 2 in 2022 and GenCast in 2020 with HRES on common dates.
Use GFS and all 31 GEFS members on the first and fifteenth of each month in 2022.
Compare the score from mean weather with the mean of the member scores.
Report the small sample explicitly. Separate AI hindcasts from operational archives.
Do not rank providers across different dates. Keep the five-site GFS and AIFS comparison separate.
The WeatherMesh experiment requires an authorized export. No proxy counts as a WeatherMesh score.

All analyses except the primary contrast are exploratory. Keep unfavorable results.

## Audit changes before fitting

An adversarial review identified a verification issue with the alert budget.
The primary result ranks verified days, as in the pilot. A second ranking spends alerts even when the future reading fails.
Report both rankings and the 2019 cutoff on all eligible opportunities.
A missing prior reading gives the trend baseline a zero change.

Give both tree classifiers the local decline threshold as a predictor.
For a threshold of q ticks, the neural CDF uses the initial value minus (floor(q) + 0.5) ticks.
This accounts for the strict comparison on the discrete probe scale.
Use a temperature endpoint control for GenCast. Also evaluate the neural models on the pilot calendar without refitting.
These checks are exploratory. The primary question and partitions stay fixed.

For a verification-only timing audit, use the first hourly crossing of the event threshold.
Also measure the first of two consecutive readings at least three ticks below the decision value.
Require complete future hours for these timing summaries.
Define a stable high as the 24-hour maximum with a total range of at most three ticks.
The three-tick rule is an exploratory sensitivity check. It does not measure the probe error.
