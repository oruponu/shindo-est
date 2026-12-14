# Attenuation relation fixture

`expected.csv` contains the expected values used by `src/equation.test.ts`
to test the TypeScript attenuation relation (`src/equation.ts`): seven
hypocenters, each paired with the same 88 stations, 616 rows in all.

## Source

The values come from a Python reference implementation that is not part of
this repository. It applies the relation of Si and Midorikawa (1999) to the
features the training package computes, so the logarithm of the
hypocentral distance is rounded to float32 precision, as it is in training.

| File | SHA-256 |
|---|---|
| `equation.py` (the relation) | `9dc26a459c5845e63ebc806643a7a8bdd649f73f3da8e47eab2c961a9fbb0049` |
| `web_fixture.py` (the fixture generator) | `57e14abe935f4eba76c65adf31063081f57acca9d51e4669cfab870fa117b425` |

The features were computed by `training/features.py` at commit
`f25a87cde34553745579c5c91de1c59e0d22e4b5`, with the `shindo_est`
extension built from that commit and the Slab2 grids in `data/slab2/`.

The command, run in WSL from the repository root with the training venv's
Python, where `TOOLS` is the folder of the reference implementation:

```sh
PYTHONPATH=.:$TOOLS python $TOOLS/web_fixture.py \
  --stations web/public/data/code_p.dat \
  --out web/fixtures/equation/expected.csv
```

`code_p.dat` is the station list included in the web data release
`model/jma-2004-2024-no-arv-1` (SHA-256 in `web/release.json`).

## Inputs

Every 50th station in operation (with no end date) in `code_p.dat` is
selected, starting with the first and following the order of the file: the
1st, 51st, 101st, and so on. All selected stations have an ARV of 1.0.
Their coordinates are converted from degrees and minutes in the station
list to decimal degrees.

| # | Purpose | Latitude | Longitude | Depth (km) | Mj |
|---|---|---|---|---|---|
| 1 | Kumamoto 2026 | 32.625 | 130.678 | 16.0 | 7.1 |
| 2 | Off Sanriku 2026 | 39.8417 | 143.157 | 19.0 | 7.7 |
| 3 | Lower edge of the Mw 6.3 tier and of the depth range | 35.0 | 139.5 | 6.0 | 6.471 |
| 4 | Below Mw 5.8 (out of range) | 35.0 | 139.5 | 30.0 | 5.9 |
| 5 | Upper edge of the depth range | 36.0 | 140.0 | 120.0 | 6.8 |
| 6 | Just beyond the depth range | 36.0 | 140.0 | 121.0 | 6.8 |
| 7 | Deepest hypocenter for which the page evaluates the relation | 33.0 | 137.0 | 150.0 | 7.0 |

## Columns

`latitude`, `longitude`, `depth`, `magnitude` are the hypocenter parameters;
`site_latitude`, `site_longitude`, `arv` the station parameters;
`instrumental` the instrumental intensity, written with Python's `repr`;
`class` the JMA intensity class (0 to 9) returned by
`shindo_est.intensity_class`; `within_range` is 1 when the row is within
the range of the data used to fit the relation (`equation.in_range`, with
the hypocenter's Mj and depth as given), otherwise 0.

## Data source

The station coordinates come from the JMA station list (`code_p.dat` in
`code_p.zip`). Source: Japan Meteorological Agency website
(https://www.data.jma.go.jp/eqev/data/bulletin/shindo_e.html), edited:
88 stations were selected and their coordinates were converted to decimal
degrees.
