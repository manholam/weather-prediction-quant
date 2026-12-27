# Data sources

All data are real and public. Three airport stations are used, LaGuardia (KLGA), O'Hare (KORD) and
London City (EGLC), for local dates 2023-10-01 to 2026-10-15, with Polymarket order books for the
same cities. URL, licence, fetch time and SHA-256 of each file are in `data/sample/MANIFEST.json`.
The forecast and file-time downloads are `python -m weather_pm_quant.ingest.airports`; they are
cached in the gitignored `data/raw/`, and a run that stops before all file times are read says so,
so that running it again carries on.

## Forecasts: Open-Meteo Previous-Runs API, GFS

- Endpoint: `https://previous-runs-api.open-meteo.com/v1/forecast`.
- Pinned model: `models=gfs_global` (NOAA NCEP GFS). `gfs_seamless` is not used: it blends in
  HRRR over the US, which would mix models across cities.
- Variable: hourly `temperature_2m_previous_day1`, "the value predicted 24 hours before valid
  time" (Open-Meteo documentation). The daily maximum is taken over the station's local calendar
  day, giving one fixed day-ahead lead. Other lead variables exist but are not used.
- Requests use `timezone=GMT` and the hours are grouped into local days here. Reason (verified
  by a live probe against a UTC request): for a request with `timezone=America/New_York` the API
  returned a single fixed offset (-04:00, today's) for hours in March 2024 that were really at
  -05:00, so API-side local days are mislabelled by one hour across daylight-saving changes.
- A local day is kept only if every one of its 23/24/25 UTC hours is present and non-null; any
  day with a missing hour is dropped (a maximum over a partial day is biased).
- Forecast coordinates are the airport's (requested, not API-resolved). The API snaps to its model
  grid (a LaGuardia request at 40.7794, -73.8803 resolved to 40.827, -73.828), so the forecast is
  for the surrounding grid cell.

### The `known_at` assumption

The archive records no publication time, so `known_at_utc` is **assumed**:

1. Each hourly value comes from the latest 6-hourly GFS cycle at or before `valid time - 24 h`.
   A local-day maximum therefore mixes up to four cycles.
2. `cycle_time_utc` is the latest cycle that can contribute: the latest 6-hourly cycle at or
   before `(last valid hour of the local day) - 24 h`.
3. `known_at_utc = cycle_time_utc + 6 h`. The 6 h publication lag is a conservative round
   number, not a measurement.

Under this assumption every cycle feeding the daily maximum is available at `known_at_utc`, which is
00:00 UTC on the target day for London and 06:00 UTC for New York and Chicago. The
archive is reconstructed by Open-Meteo rather than a verbatim copy of what a live forecast showed,
and its fidelity against live fetches is **unverified**.

Observation `known_at_utc` is also assumed: 12:00 UTC on the day after the local date.

The studies take the decision for a target day at the `known_at_utc` of that day's forecast (its
first version) and read their inputs as of that instant.

The first non-null GFS day in the archive was 2021-03-23 (probe of 2026-10-26). Every hour from
2023-12-30 to 2024-01-18 was null, so those days are dropped from the day-ahead file; the dates are
listed per city in the manifest.

### Licence and attribution

- Open-Meteo data are **CC BY 4.0** (https://open-meteo.com/en/licence): attribution with a link
  to https://open-meteo.com/ is required and changes must be indicated (daily maxima are derived
  from hourly values).
- The free API is for non-commercial use with fewer than 10,000 calls per day
  (https://open-meteo.com/en/terms); the fetch code makes a few dozen requests and pauses
  between them.
- Upstream: NOAA NCEP GFS, a US federal product (public domain).
- Citation: Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software]. Zenodo.
  https://doi.org/10.5281/ZENODO.7970649

## Truth: airport daily maximum

Daily maximum temperature over the station's local calendar day, from the public METAR reports at
each airport (IEM archive). This repository does not rebuild the file.

Licence: the Iowa Environmental Mesonet (IEM) states that the materials on its website "are in the
public domain and may be used freely by anyone for any lawful purpose" and asks for attribution
(https://mesonet.agron.iastate.edu/disclaimer.php).

LaGuardia 2024-06-30 is left out: its source report is corrupt.

### GFS forecasts at the airports

Two files at the airport coordinates (EGLC 51.5053, 0.0553). Licence, attribution and local-day
rules are those of the Open-Meteo section above (CC BY 4.0).

- `openmeteo_airport_dayahead_tmax.parquet`: `temperature_2m_previous_day1`, with the same
  cycle and `known_at` rules as above.
- `openmeteo_airport_sameday_tmax.parquet`: `temperature_2m`, the Previous-Runs "day 0" series.
  **It is not available at the decision time.** It exists only to show the effect of
  look-ahead. Under the same assumption, `cycle_time_utc` is the latest 6-hourly cycle at or
  before the last valid hour of the local day and `known_at_utc` is that cycle plus 6 h, which
  is at or after the end of the local day.

### GFS file times

`data/sample/gfs_publication_times.parquet` (`cycle_time_utc`, `last_modified_utc`) holds, for
every 00, 06, 12 and 18Z cycle from 2023-09-30 to 2026-10-15, the last-modified time of
`gfs.YYYYMMDD/HH/atmos/gfs.tHHz.pgrb2.0p25.f030` in the public bucket
`noaa-gfs-bdp-pds`. The day-ahead forecast uses leads of 24 to 29 h, so f030 is one hour past
the longest of them. Cycles the bucket does not list are named in the
manifest.

- The delay (last-modified minus cycle time) is a **lower bound** on when this study could have
  had a forecast: it times NOAA's own files, while the forecasts here come through Open-Meteo,
  whose extra delay is not measured.
- A last-modified time can be later than first publication if a file was uploaded again.
- Over the 4448 cycles the median delay is 3.70 h and the 95th percentile 3.96 h. Three cycles
  are outliers, taken as more than 6 h (the publication lag this repository assumes): 7.47 h
  (2026-02-21 06Z), 7.32 h (2024-06-24 18Z) and 7.04 h (2025-10-20 06Z). Whether these were
  late first publications or re-uploads is not known.
- Licence: NOAA data disseminated through NOAA Open Data Dissemination "are open to the public
  and can be used as desired"; NOAA requests attribution and does not permit implying its
  endorsement (https://registry.opendata.aws/noaa-gfs-bdp-pds/).

## Polymarket

`data/sample/polymarket/` holds the daily-maximum events for New York, Chicago and London, target
dates 2026-08-24 to 2026-10-15: the 11 buckets of each event with the settled outcome and the taker
fee recorded then, the order book of each bucket at the decision time, and the best bid and ask in
each of the hours before it. They come from the author's own archive of the public order-book feed;
past books cannot be fetched again. Polymarket's terms of use apply: https://polymarket.com/tos.

A book is known at the later of when it was received and the venue's own time. The decision time of
an event is when its day-ahead forecast is assumed known. `make fetch` writes live snapshots to the
gitignored `data/raw/`. The venue's contract structure is in `docs/POLYMARKET.md`.
