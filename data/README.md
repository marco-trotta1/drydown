# Snapshot and provenance

The included extracts support offline evaluation. All dates use UTC.
`SHA256SUMS` pins the six input files. The evaluator checks their bytes before fitting.

| File | Contents |
|---|---|
| `uscrn.csv` | NOAA volumetric moisture (m³/m³) and temperature (°C) at 5 cm, hour ending at 06 UTC |
| `atmosphere.csv.gz` | Site, 00 UTC initialization date, end lead in hours, 2 m temperatures, 10 m speed, incident energy and precipitation |
| `runs.csv` | Requested cycles, selected cells, product versions, snapshot IDs and coverage |
| `gfs_soil.csv` | GFS total volumetric water at +6 and +54 hours in the 0–10 cm and 10–40 cm layers |
| `hourly.csv.gz` | Verification only. Valid 5 cm moisture in thousandths of m³/m³, one column per station |
| `gauges.csv` | Verification only. NOAA gauge totals over (06 UTC, +48 h], missing if one hourly value is absent |

## Sources and transformations

- [NOAA NCEI USCRN hourly02](https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/README.txt). Read WBAN, UTC_DATE, UTC_TIME, P_CALC, SOIL_MOISTURE_5 and SOIL_TEMP_5.
  Keep the reported hourly averages. Replace missing codes with empty values. See [station selection and calibration](../PROTOCOL.md).
- [NOAA NWS NCEP GFS data processed by dynamical.org](https://dynamical.org/catalog/noaa-gfs-forecast/) from NOAA Open Data Dissemination archives.
  Use versioned point forecasts from the [dynamical.org API](https://dynamical.org/api/). Use the [Magnus approximation](https://mrg.rsmas.miami.edu/Humidity.html) for GFS dew point.
  Integrate hourly precipitation rates in kg/m²/s for 3,600 seconds each. Sample solar flux only at six-hour resets.
- [ECMWF AIFS Single forecast data processed by dynamical.org](https://dynamical.org/catalog/ecmwf-aifs-single-forecast/) from ECMWF Open Data.
  Use the supplied dew point. The rates and fluxes describe six-hour intervals. Multiply by 21,600 seconds.
  For both providers, compute wind speed from the two horizontal components. Convert incident energy to MJ/m² and water to mm.
- [NOAA GFS on AWS](https://registry.opendata.aws/noaa-gfs-bdp-pds/). Use the GRIB2 inventory to read only SOILW at the two endpoints.
  Check layer, reference time and lead time in each message. Use the nearest grid cell.

The forecast extracts include modified data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[ECMWF terms](https://www.ecmwf.int/en/forecasts/datasets/open-data) apply to AIFS. No provider endorses this analysis.

## Rebuild from the archives

Run these commands from the repository root. The first three commands require internet access.
They cache the responses locally. To resume a download, repeat its command.
Archive revisions can change the snapshot. Compare the new checksums and coverage with the committed files.

```sh
uv run --frozen python -m drydown.archive
uv run --frozen --extra rebuild python -m drydown.bulk
uv run --frozen --extra rebuild python -m drydown.soil
uv run --frozen python -m drydown.prepare
git diff -- data/SHA256SUMS
```

The point API limits hourly and daily requests. The downloader waits for the server's retry interval.
The snapshot uses point queries for GFS and the first 182 AIFS dates.
The last 183 AIFS dates use [direct access](https://dynamical.org/api/direct-access/) to the same Icechunk snapshot.
On the 1 April 2025 overlap cycle, all six fields matched across five stations and ten leads, including missing values.
The rebuild uses the pinned bulk store for all AIFS dates. This downloads spatial chunks and can transfer several gigabytes.
Use the included inputs for routine work. The optional `--include-aifs` flag uses point queries for both models instead.

The station files cover 2016 through 2026. A station can start later or have missing readings.
The snapshot ends on 2 April 2026. This provides the last verification endpoint.
A missing forecast step excludes the entire station cycle. No analysis, later cycle or observed weather fills a forecast gap.
