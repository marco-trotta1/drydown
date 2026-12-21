# National data

Read the extracts with NumPy and leave pickle loading disabled. Verify the files with `python -m national.snapshot`.
The manifest also covers the 60 sets of neural weights. The code uses no customer observations.

## Schema

`sites.csv` lists each station candidate, the NOAA WBAN identifier, coordinates, the region and the number of valid reference seasons.
Select rows with `valid_seasons > 0` in file order for all national arrays.
The region numbers run from west to east. Coordinates use positive east longitude.

`observations.npz` contains NOAA USCRN samples from 2012-01-01 00 UTC through 2022-12-31 12 UTC at 12-hour intervals.
The axes are station, valid time and depth where applicable. The depths are 5, 10, 20, 50 and 100 cm.
Use NaN for missing data. Times denote interval ends.

| Field | Definition |
|---|---|
| vwc | Volumetric water content in thousandths of m³/m³ |
| lag6 | Same quantity six hours earlier |
| peak | Maximum of 25 complete hourly surface readings ending now |
| rain | Sum of 12 complete hourly gauge totals in mm |
| temp | Mean of the air temperatures at the endpoint and six hours earlier in °C |

Read the [NOAA file specification](https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/README.txt).
Use UTC time, T_CALC, P_CALC, soil moisture and soil temperature. Reject moisture outside [0,1].
Require positive soil temperature at each depth. No interpolation fills gaps.
Station selection uses the 2022 file inventory. It can exclude stations that closed or changed names.
The [pilot](../README.md) uses a separate 06 UTC clock.
`pilot.npz` supplies its 0, 6, 12, 24, 48 and 168 hour moisture lags and 2016–2021 seasonal medians in m³/m³.
Use station order OR, AZ, KS, OH, SC. This file covers the pilot test year only.

## Forecast data

Each provider file contains `dates` and `weather`. Dates denote 00 UTC initializations.
The axes of weather are station, date, optional member, 12-hour step and variable (rain in mm, temperature in °C).
Use the nearest 1.5° cell. The first step uses the interval (+12, +24] from initialization.
Add consecutive six-hour accumulations. Average the temperatures at the two endpoints.
GenCast supplies a 12-hour total and one endpoint temperature. Clip negative forecast rain to zero before aggregation.
The national analysis requires complete HRES inputs for all 14 steps.

| File | Source | Schedule | Steps |
|---|---|---|---:|
| hres | ECMWF IFS HRES | Daily 2016–2022 | 14 |
| hres_endpoint | Same HRES rain with only endpoint temperatures | Daily 2020 | 4 |
| graphcast | GraphCast, HRES initialization v2 | 1 Jan to 21 Dec 2022 | 4 |
| wn2 | WeatherNext 2 ensemble mean | 1 Jan to 21 Dec 2022 | 4 |
| gencast | GenCast ensemble mean | 1 Jan to 24 Dec 2020 | 4 |
| gfs | NOAA GFS | 1st and 15th of each month in 2022 | 4 |
| gefs | NOAA GEFS control then perturbations 1–30 | Same 24 cycles | 4 |

Use the [WeatherBench 2 data guide](https://weatherbench2.readthedocs.io/en/latest/data-guide.html) and [exact object names](../../national/weather.py).
The data use the conservative grid with poles. The extractor reads only necessary time chunks.
The [NOAA GFS](https://registry.opendata.aws/noaa-gfs-bdp-pds/) and [GEFS](https://registry.opendata.aws/noaa-gefs/) archives provide GRIB2 fields.
The downloader checks the initialization, valid time, variable, units and coordinates.
It averages nine 0.5° cells centered on each comparison cell. This differs from conservative area weighting.
The AI forecasts are retrospective. Their initial conditions, training periods and archive revisions can differ.
The provider tests compare complete systems. They cannot isolate the skill of an architecture.

## Attribution

The station and NOAA model data come from NOAA. Google provides WeatherBench 2.
Google LLC holds copyright for [GraphCast](https://storage.googleapis.com/weatherbench2/datasets/graphcast_hres_init_v2/LICENSE)
and [GenCast](https://storage.googleapis.com/weatherbench2/datasets/gencast/LICENSE) (2024–2026)
and [WeatherNext 2](https://storage.googleapis.com/weatherbench2/datasets/fgn/LICENSE) (2025–2026).
Their forecast data use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Drydown extracts cells, converts units, aggregates intervals and clips negative precipitation.
The map uses [Natural Earth](https://www.naturalearthdata.com/downloads/110m-cultural-vectors/110m-admin-1-states-provinces/)
state boundaries at 1:110m. The extract excludes Alaska and Hawaii.

The following text comes from the [ECMWF license](https://storage.googleapis.com/weatherbench2/datasets/hres/LICENSE).

> Copyright statement: Copyright "This service is based on data and products of the European Centre for Medium-Range Weather Forecasts (ECMWF)".
> Source www.ecmwf.int
> Licence Statement: This ECMWF data is published under a Creative Commons Attribution 4.0 International (CC BY 4.0). https://creativecommons.org/licenses/by/4.0/
> Disclaimer: ECMWF does not accept any liability whatsoever for any error or omission in the data, their availability, or for any loss or damage arising from their use.

The verification-only `trace` array starts on 31 December 2019 at 12 UTC.
It contains hourly surface readings in thousandths of m³/m³. The predictor builder does not load it.
