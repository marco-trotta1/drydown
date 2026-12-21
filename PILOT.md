# Drydown · Five-site pilot

**Can a weather forecast flag rapid soil drying before a probe shows it?**

At five NOAA stations, adding GFS forecasts to sensor history raised detections from **58 to 71 of 113** rapid declines.
Each model issued 183 warnings. A simple rule that flagged the wettest soils caught **62**.

Evidence for early warning is thinner. Only 10 events began at a 24-hour moisture high.
The full model caught eight and soil history caught seven.

![Recall at a fixed alert budget and gains and losses by station](results/drydown.png)

[Vector figure](results/drydown.pdf) · [Decision ledger](results/decisions.csv) · [WeatherMesh-6 adapter](WEATHERMESH.md) · [Evaluation plan](PROTOCOL.md)

## The experiment

At Irrigant, persistence beat six models on average error across 8,525 forecasts. Some models reduced the largest misses.
That motivated a separate question. Which days merit a warning?

An event is a 48-hour moisture decline at 5 cm above the station's seasonal 90th percentile from 2016–2021.
I trained gradient-boosted trees on four stations and tested the fifth on future dates, rotating through all five.
The [test year](results/coverage.csv) covered April 2025 through March 2026.

| Ranking rule | Hits | Recall | Precision | Episodes caught |
|---|---:|---:|---:|---:|
| Previous day's decline | 37 | 32.7% | 20.2% | 23/63 |
| Local wetness percentile | 62 | 54.9% | 33.9% | 37/63 |
| M1 · Soil history, trends and season | 58 | 51.3% | 31.7% | 37/63 |
| M2 · M1 plus temperature, dew point, wind and sunlight | 64 | 56.6% | 35.0% | 39/63 |
| M3 · M2 plus precipitation | 71 | 62.8% | 38.8% | 44/63 |

I ranked all eligible days per station and allowed one warning per ten days, rounded. Consecutive positive starts form one episode.
This budget requires hindsight. An [online rule](results/online.csv) caught 63 events with 216 warnings for M3 and 61 with 252 for M1.

## What held up

- **The baseline matters.** M3 gained 11.5 percentage points over M1. The [paired 95% interval](results/recall.csv) was +0.9 to +22.0 points with fixed alerts.
  [Reselecting alerts](results/sensitivity.csv) in each resample gave −1.9 to +17.7 points.
  Against wetness, M3 gained 8.0 points (0.0 to +17.0). [Oregon](results/leave_one_out.csv) supplied five of the nine extra hits.
- **Rain changed the false alarms.** [Gauges](results/rain_changes.csv) recorded at least 1 mm for 19 of 33 false alarms unique to M2.
  They did so for 7 of 26 unique to M3. The contribution of rain alone remains uncertain.
- **Wetting often came first.** Of 52 events without a prior daily decline, 51 followed wetting.
  M3's 71 hits preceded the [threshold crossing](results/timing.csv) by a median of 29 hours. Drying could already have started.

## Swap the forecast

I froze the classifiers and replaced GFS with [ECMWF AIFS Single](results/aifs/recall.csv) on the same 1,815 station days.
M2 caught 68 events instead of 64. M3 caught 71 with either provider, gaining three and losing three.
Blending GFS [surface soil forecasts](results/soil/metrics.csv) with M2 reduced hits from 64 to 57.

**WeatherMesh-6 remains unscored.** The [adapter](WEATHERMESH.md) accepts WM-6 Global ensemble means and tests both native soil layers.
It excludes historical precipitation by default because [WindBorne reports artifacts](https://api.windbornesystems.com/models/about-our-models/weathermesh-6/).

## Reproduce

Install [uv](https://docs.astral.sh/uv/). Run these commands from the repository root.

```sh
make pilot
make test
```

The repository includes [checksummed data and rebuild instructions](data/README.md). After dependency installation, evaluation runs offline.

I assumed the 00 UTC forecast and current sensor reading were available by 06 UTC. I could not verify historical delivery times.
Five probes and one year cannot establish farm impact. Drainage, temperature effects and grid mismatch can affect the result.
