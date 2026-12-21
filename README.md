# Drydown

**Can a weather forecast warn about rapid soil drying before a probe shows it?**

Weather helped identify **420 more rapid declines** at the same alert budget across 111 NOAA stations.
The evidence for advance warning is weaker. When the probe was at a 24-hour high, the gain fell to **three of 862 events**.

[Read the eight-page paper](paper/drydown.pdf) · [Inspect the decisions](results/national/ledger.csv.gz) · [Run WeatherMesh-6](WEATHERMESH.md) · [Reproduce](REPRODUCE.md)

![Detection rates at a fixed alert budget and the change in hits at each station](results/national/national.png)

## The test

At Irrigant, persistence beat six models on average error across 8,525 forecasts. Some models reduced the worst misses.
That prompted a different question. With only one warning per ten days, which events could a forecast help catch?

I used 228,620 station days in 41 states. A rapid decline exceeds the station’s seasonal 90th percentile of 48-hour decreases at 5 cm.
The [evaluation plan](NATIONAL.md) fixes the reference years, time splits, longitude bands and primary comparison before fitting.
Each fold excludes a region from training and validation. All test dates fall in 2020–2022.

| Model | Hits out of 8,390 | Recall | Brier score ↓ |
|---|---:|---:|---:|
| Previous daily decline | 2,091 | 24.9% | |
| Local wetness rank | 3,619 | 43.1% | |
| Boosted trees with soil history | 4,272 | 50.9% | 0.0577 |
| **Same trees with HRES temperature and rain** | **4,692** | **55.9%** | **0.0531** |
| Neural residual with weather | 4,201 | 50.1% | 0.0654 |
| Neural water balance with weather | 4,167 | 49.7% | 0.0664 |

Each model issued 9,480 warnings. Weather gained 849 hits and lost 429.
The [paired gain](results/national/decline_pairs.csv) was **5.0 percentage points**, with a 95% station interval of 4.1 to 5.9 points.
Resampling calendar months gave 3.6 to 6.4 points.
The budget ranks each station-year in hindsight. [Fixed cutoffs](results/national/issuance.csv) trained on 2019 scores produced different alert counts.

## What changed the decisions?

- **Rain mattered most.** [Adding rain alone](results/national/followup.csv) gained 381 hits. Temperature alone gained 125. The effects overlap.
  A [simple rule](results/national/priority.csv) that prioritized forecasts below 1 mm of rain made the wetness baseline worse.
- **Threshold lead differs from onset.** Among 4,385 hits with complete hourly traces, the [median lead](results/national/timing.csv) to threshold crossing was 27 hours.
  Drying could already have started. At a stable 24-hour high, the weather trees caught none of just 22 events.
- **The physical model lost.** The [five-layer network](national/model.py) conserves water in its storage update.
  It reduced [surface error](results/national/continuous.csv) against persistence but lost to the trees on event recall.
  The [depth figure](results/national/depths.pdf) and [reliability curves](results/national/diagnostics.pdf) show where it struggled.

## What would WeatherMesh change?

In a [follow-up](results/national/followup.csv), I froze the weather trees and swapped forecasts on the same 29,983 station days in 2022.
On 28,929 days with complete gauges, WeatherNext 2 reduced [rain MAE](results/national/transfer.csv) from 3.36 to 3.17 mm against HRES.
The 95% station interval for the reduction was 0.14 to 0.24 mm.
It gained 72 detections and lost 68. The recall difference was +0.15 points, with a 95% interval of −0.49 to +0.88.
The repository also compares GraphCast, GenCast, GFS and 31 GEFS members on their respective matched dates.
The AI forecasts are retrospective.

**WeatherMesh-6 remains unscored.** Its [historical window](https://api.windbornesystems.com/models/about-our-models/weathermesh-6/) starts in April 2025.
The [five-site pilot](PILOT.md) covers that window. Adding GFS temperature, dew point, wind, solar radiation and rain raised hits from 58 to 71 of 113.
AIFS Single also caught 71. The [adapter](WEATHERMESH.md) tests atmospheric swaps and both native soil layers.
It excludes historical WeatherMesh precipitation until the user reviews WindBorne’s documented artifacts.

## Run locally

Install [uv](https://docs.astral.sh/uv/). The repository includes [checksummed data](data/national/README.md), model weights and training logs.

```sh
make test
make reproduce
```

Use `make pilot` for the original experiment. See [the reproduction guide](REPRODUCE.md) for refits and raw data retrieval.

These results describe instrumented stations with local history. A shallow decline can reflect drainage after rain.
No experiment here establishes crop stress, irrigation savings or historical delivery latency.
