# Drydown · Forecasting rapid soil drying

A rain forecast can change which days deserve a warning. The harder question is whether it helps before the probe shows a decline. I tested both questions on 111 NOAA stations across 41 states, using weather forecasts and hourly soil observations.

![National results](../results/national/national.png)

## More detections, little evidence of advance warning

At the same warning budget, boosted trees with ECMWF weather caught 4,692 of 8,390 rapid declines. Trees with soil history alone caught 4,272. The gain was 5.0 percentage points in recall. A paired 95% interval across stations ran from 4.1 to 5.9 points. Weather improved the count at 84 stations, tied at 12 and reduced it at 15.

At a 24-hour moisture high, the difference shrank to three detections among 862 events. A forecast helps rank future losses. These results leave open whether it can routinely anticipate the start of drying.

## What matters for forecast evaluation

Adding rain alone recovered 381 of the 420 extra detections in an exploratory refit. On the matched 2022 dates, WeatherNext 2 gained 72 hits over HRES and lost 68. Even a lower weather error need not translate into more successful alerts. The neural water balance also lost to the simpler trees on the primary task.

> Independent analysis by Marco Trotta. The national comparison uses archived HRES and public forecast data. WeatherMesh-6 remains unscored. The final section describes a matched experiment on its historical window.

# Stations, clocks and holdouts

A decision uses the 12 UTC soil observation and the forecast initialized at 00 UTC that day. The first weather bin covers hours 12 to 24 after initialization. The 48-hour outcome therefore ends at forecast hour 60. The archive cannot guarantee timely sensor delivery.

## What counts as a rapid decline?

Let θ(t) denote volumetric moisture at 5 cm. A positive event requires θ(t) − θ(t + h) to exceed both zero and the local 90th percentile of signed decreases. Estimate that percentile separately for each lead, station and meteorological season. Index the season by the start date. Use at least 60 valid reference pairs. Compare integer probe ticks before rounding the difference for display. Each tick is 0.001 m³/m³.

## The test withholds both locations and dates

| Period | Stations in a fold | Use |
|---|---|---|
| 2012–2015 | All | Local thresholds and typical values |
| 2016–2018 | Four longitude bands | Model fitting |
| 2019 | Same four bands | Neural selection and tree cutoffs |
| 2020–2022 | Remaining band | Evaluation only |

The band boundaries are 115°W, 103°W, 95°W and 84°W. Rotate the test band through all five positions. Exclude the last seven starts at each split boundary. Local calibration and sensor history remain available at the held-out site. This design tests regional transfer at instrumented sites. The 111 sites occupy 102 weather cells. No cell spans two folds.

The 2022 NOAA hourly inventory supplied 130 candidate stations. Of these, 87 qualified in four seasons and 24 in three. The inventory excludes sites that closed or changed names. Reject readings outside [0, 1] and require positive soil temperature at each verified depth. Missing or frozen readings remove verification opportunities. Cold climates contribute fewer winter days.

The panel contains 228,620 station days. The fitting years supply 99,849 starts before regional exclusion. The selection year supplies 32,337. Of 96,434 future starts, 95,920 have a valid 48-hour threshold. Missing verification removes another 1,461.

## What does one warning per ten days mean?

Rank scores within each station and year. Round 10% of verified starts to the nearest whole number. Earlier dates win ties. This is a comparison of rankings with hindsight. It can issue two alerts on adjacent days. A separate check spends alerts on days with missing future readings. A fixed threshold uses only scores from 2019.

> The [NOAA hourly specification](https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/README.txt) defines the station fields. [WeatherBench 2](https://weatherbench2.readthedocs.io/en/latest/data-guide.html) supplies the ECMWF HRES and AI forecast grids. The extract retains the nearest 1.5° cell.

# A constrained forecast of the soil column

The primary comparison uses two boosted classifiers for each lead. Both receive the seasonal threshold, wetness rank, annual phase and soil observations. The second also receives 12-hour precipitation totals and air temperatures through the verification time. Each classifier uses 100 boosting rounds, up to 15 leaves per tree and a learning rate of 0.07.

## A separate test of water conservation

Five stores represent the readings at 5, 10, 20, 50 and 100 cm. Multiply moisture fractions by assumed thicknesses of 75, 75, 150, 450 and 250 mm. A shared neural network updates the stores every 12 hours. It receives the initial history encoding, current column, rain, air temperature and elapsed step.

| Operation | Constraint in each step |
|---|---|
| Infiltration | Admit a learned fraction of rain into the surface |
| Removal | Limit loss to available water and 4 mm per layer |
| Drainage | Move a fraction of remaining water down one layer |
| Overflow | Discharge water above the layer thickness |
| Closure | Final storage = initial storage + rain − loss − discharge |

Discharge includes rejected rain and bottom drainage. The cap bounds water content at one. It does not estimate soil porosity. Snow, upward flow, lateral transport and irrigation are absent. Many flux combinations can reproduce a probe reading. The estimated losses have no direct flux supervision.

The residual network learns free changes in each layer with the same hidden widths. A sensor-only variant zeros both weather channels. A fourth variant discharges all drainage without passing it to the layer below. The fixed bucket instead routes excess above 0.40 m³/m³ down and removes a temperature-dependent surface demand.

## Probabilistic training

Each neural model predicts a logistic location and scale at each depth and for the shallow profile. Minimize the continuous ranked probability score over observed targets. Average probabilities across three seeds. For discrete probes, evaluate the CDF halfway between the last negative and first positive moisture ticks. Conservation constrains the location only. The logistic tails can extend outside physical bounds.

Each network has 6,345 trainable parameters. AdamW minimizes the masked loss for up to 30 epochs. Five epochs without improvement stop training. The 2019 validation score selects each checkpoint. The repository records all 60 training runs.

> This approach follows earlier work on [mass-conserving recurrent networks](https://proceedings.mlr.press/v139/hoedt21a.html). The simple column and its ablations test a modeling choice. They do not establish that conservation is a new idea.

# Skill at a fixed warning budget

Both primary models issued 9,480 warnings. The weather model gained 849 events and lost 429. Consecutive positive starts form 4,793 distinct episodes. The weather model caught 2,988 episodes, compared with 2,810 for soil history. This smaller difference matters when a user needs only one warning per episode.

| Ranking at 48 hours | Hits | Recall | Precision | Brier score |
|---|---|---|---|---|
| Previous daily decline | 2,091 | 24.9% | 22.1% | – |
| Seasonal wetness rank | 3,619 | 43.1% | 38.2% | – |
| Soil history trees | 4,272 | 50.9% | 45.1% | 0.0577 |
| Soil history and HRES trees | 4,692 | 55.9% | 49.5% | 0.0531 |
| Neural residual | 4,201 | 50.1% | 44.3% | 0.0654 |
| Neural water balance | 4,167 | 49.7% | 44.0% | 0.0664 |

![Recall and reliability](../results/national/diagnostics.png)

> Left, each lead uses its own historical threshold. Right, the diagonal marks perfect calibration. Points show probability bins with at least 100 starts. Lower Brier scores indicate lower mean squared probability error.

## Does the gain survive a change of budget?

At a 5% budget, weather raised recall from 31.7% to 35.6%. At 20%, recall rose from 73.1% to 78.1%. The main 10% result also survived a change of resampling unit. Resampling 36 shared calendar months gave a 95% interval of +3.6 to +6.4 points. Both intervals hold decisions fixed across 3,000 paired draws. Neither includes training variation.

Charging all 9,621 alerts, including unverified starts, gave 4,686 hits with weather and 4,261 without. Fixed 2019 cutoffs produced 4,314 hits from 7,495 warnings with weather and 3,666 from 6,773 without. Those cutoffs permit different alert rates.

# Where the warnings moved

The two classifiers agreed on 7,073 warnings. Each issued 2,407 others. Median forecast rain was 10.90 mm for warnings dropped by the weather model. It was 0.11 mm for warnings added. Among dropped false alarms with complete gauges, 1,517 of 1,897 received at least 1 mm. Only 225 of 1,475 added false alarms received that much.

## The rain tradeoff

| Observed next 48 hours | Events | History alerts | Weather alerts | Change in hits |
|---|---|---|---|---|
| Less than 1 mm | 6,402 | 5,206 | 6,607 | +531 |
| At least 1 mm | 1,693 | 3,921 | 2,493 | −136 |
| Incomplete gauge | 295 | 353 | 380 | +25 |

These are slices of the original alerts. The two arms do not spend equal budgets within each slice. Future gauge totals describe outcomes only. The models never observe them at decision time.

A simple alternative gives every forecast below 1 mm priority, then ranks by wetness. It caught 2,843 events, versus 3,619 for wetness alone. Applying the same rule to the sensor trees cut hits from 4,272 to 3,598. A hard rain rule throws away high-risk cases. These tests follow inspection of the main result.

## Where does the result travel?

The gain ranged from 4.2 points in 2020 to 5.9 in 2021. All five regional estimates were positive. The central band gained 8.0 points, versus 1.8 in the west. The western interval included zero. Winter lost 14 hits, while spring and summer gained 168 and 184. Frozen probes restrict the winter comparison.

## Did the model warn before drying started?

For 4,385 weather hits with complete hourly traces, the median time to cross the event threshold was 27 hours. The middle half ranged from 14 to 35 hours. A much smaller drop can occur sooner. The first of two consecutive readings at least three ticks below the decision value occurred after a median of four hours across 4,384 hits.

At the highest reading of the preceding 24 hours, weather caught 616 events and history caught 613. The paired change was +0.35 points with a 95% station interval of −2.58 to +3.56. Weather spent 1,259 warnings on these starts, compared with 1,353 for history.

Requiring a total range of at most three ticks over that day left just 22 positive starts. Weather caught none, history caught one and wetness caught seven. A high can follow a recent wetting pulse. Neither test identifies the physical onset of evaporation or crop stress.

> A tick is 0.001 m³/m³. The three-tick definition is an exploratory sensitivity check. A probe can capture infiltration, redistribution and temperature effects as well as evaporation.

# A physical constraint has limits

At 5 cm, persistence had a mean absolute error of 0.01834 m³/m³ over 94,858 verified 48-hour pairs. The weather tree regressor achieved 0.01406. The water balance achieved 0.01425 and the neural residual 0.01450. The surface error gain for the water balance was 0.00408, with a 95% station interval of 0.00330 to 0.00485.

![Depth and lead skill](../results/national/depths.png)

> Cells show persistence MAE minus model MAE in thousandths of m³/m³. Positive values favor the model. Each comparison requires valid starting and ending readings at that depth. The event analysis also requires a seasonal threshold.

## Depth and routing

At 100 cm the water balance improved 48-hour MAE by 0.00001 on 67,658 pairs. The 95% interval ran from −0.00015 to +0.00016. At this depth a last-value forecast is difficult to beat. Observational coverage and variability differ by depth.

The water balance lost 34 surface hits to the residual model. Its recall difference was −0.41 points, with a 95% interval of −1.17 to +0.30. Removing vertical routing reduced hits from 4,167 to 4,156. The sensor-only neural model caught 3,907 events. These comparisons give no clear advantage to the constraint on the primary endpoint.

## A shallow dry-state crossing

Weight the readings at 5, 10 and 20 cm by 0.25, 0.25 and 0.50. Start at or above the local seasonal 20th percentile. An event ends below that level after 48 hours. Among 59,449 eligible starts, 1,737 crossed. With 5,959 alerts each, the fixed bucket caught 718, the residual 1,378 and the water balance 1,384.

The balance model achieved 79.7% recall but only 23.2% precision. The proxy reflects local history. It cannot establish root access to water, crop stress or irrigation value.

# Does forecast choice change the result?

After the primary comparison, I froze the strongest tree classifier in each fold and changed its inputs. These exploratory results use common dates within each block. The neural comparisons follow the original plan and appear in the repository.

## Replace one input at a time

| Inputs to the fitted trees | Hits | Recall | Brier score |
|---|---|---|---|
| Repeat the last 24 hours twice | 3,384 | 42.9% | 0.0651 |
| Local seasonal weather | 3,953 | 50.1% | 0.0595 |
| HRES | 4,410 | 55.9% | 0.0528 |
| HRES rain, observed temperature | 4,413 | 55.9% | 0.0528 |
| Observed rain, HRES temperature | 4,505 | 57.1% | 0.0529 |
| Observed rain and temperature | 4,500 | 57.0% | 0.0529 |

Only 89,175 days had all inputs, with 7,893 events and 8,932 warnings. Gauge rain added 95 hits but did not lower Brier error. Station observations change the spatial scale. They cannot provide an upper bound for a retrained model.

## Compare retrospective forecasts on the same dates

| Window and source | Events | Hits | Recall | Brier score |
|---|---|---|---|---|
| 2020 · HRES | 2,959 | 1,612 | 54.5% | 0.05447 |
| 2020 · GenCast mean | 2,959 | 1,630 | 55.1% | 0.05396 |
| 2022 · HRES | 2,647 | 1,483 | 56.0% | 0.05227 |
| 2022 · GraphCast | 2,647 | 1,491 | 56.3% | 0.05175 |
| 2022 · WeatherNext 2 mean | 2,647 | 1,487 | 56.2% | 0.05171 |

The 2020 block has 32,989 days and 3,305 warnings. GenCast supplies only endpoint temperatures. Sampling HRES that way gave 1,615 hits. The 2022 block has 29,983 days and 3,013 warnings. On 28,929 complete gauge days, WeatherNext 2 reduced rain MAE from 3.36 to 3.17 mm. The 95% station interval for the reduction was 0.14 to 0.24 mm. It added only four hits. Each AI recall interval against HRES includes zero. WeatherNext 2 gained 0.15 points with a 95% station interval of −0.49 to +0.88. Its Brier score fell by 0.00055 with a paired interval of 0.00014 to 0.00098.

The planned water-balance comparison gave 1,314 HRES hits and 1,318 WeatherNext 2 hits on those same dates. The forecast changes affected fewer net hits than the downstream model choice.

On a subset of 24 cycles in 2022, 2,000 starts yielded 172 events. At 191 alerts, GFS and GEFS mean inputs each caught 81. Averaging probabilities across 31 GEFS members caught 80. This sample cannot distinguish ensemble strategies reliably.

# What to test with WeatherMesh-6

The national test ends in 2022. WindBorne documents an April 2025 to March 2026 historical window for WeatherMesh-6. I used that window for a separate five-station experiment in Oregon, Arizona, Kansas, Ohio and South Carolina. No WeatherMesh data entered this study.

## A second clock and additional weather fields

Start at 06 UTC and use the same day's 00 UTC initialization. At each held-out station, fit on earlier dates from the other four. The pilot uses 2016–2021 local reference data. It verifies 1,815 days, 113 events and 183 warnings per model.

| Pilot inputs | Hits | Recall |
|---|---|---|
| Seasonal wetness | 62 | 54.9% |
| M1 · Soil history, trends and season | 58 | 51.3% |
| M2 · M1 with temperature, dew point, wind and solar energy | 64 | 56.6% |
| M3 · M2 with forecast rain | 71 | 62.8% |
| M3 · Frozen fit with AIFS Single inputs | 71 | 62.8% |

AIFS gained three events and lost three. A separate blend of M2 and two GFS soil layers caught 57 events, below M2 alone. The frozen national residual model caught 68 with GFS and 65 with AIFS. Its missing-input masks admitted six extra days. The clocks, local references and resolutions differ from the national test.

I evaluated all 32 ways to combine the five GFS and AIFS field groups. Replacing only precipitation added two hits. Combining all replacements canceled the gain. A hybrid can mix inconsistent weather fields, so this is a diagnostic.

## A specific next experiment

Use the global ensemble mean on the same cycles. Hold the classifier fixed. Replace the atmospheric fields first. Review the historical rain artifacts before substituting precipitation. Score both native soil layers as changes and test their contribution to the atmospheric ranking. Compare only shared cases and record the archive revision.

Test whether a different forecast avoids rain-related false alarms without losing drydowns after small storms. Measure both recall and Brier score. Keep a later season untouched for confirmation. A clean prospective trial would log receipt times, missed probes and irrigation actions.

I passed 31,025 rows derived from GFS through the adapter. Both pilot classifiers retained their hit counts. Both national weather networks reproduced their GFS probabilities. This validates the adapter only.

> Sources and reproduction · [WindBorne model and archive notes](https://api.windbornesystems.com/models/about-our-models/weathermesh-6/) · [WeatherMesh interface](https://github.com/marco-trotta1/drydown/blob/main/WEATHERMESH.md) · [Data sources and licenses](https://github.com/marco-trotta1/drydown/blob/main/data/national/README.md) · [Code and results](https://github.com/marco-trotta1/drydown). This work uses modified ECMWF and Google data under CC BY 4.0 and NOAA observations. No provider endorses the findings.
