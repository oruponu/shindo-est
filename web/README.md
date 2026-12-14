# Web page

A page that runs the model in the browser using WebAssembly and shows the
predicted intensity class of each station on a map, alongside the intensity
classes observed in a past quake. Everything runs on the computer that opens
the page: the files it reads are not sent anywhere. The demo page at
https://shindo-est.oruponu.net is served with the files of a model release
and loads them when it opens (see
[Data served with the page](#data-served-with-the-page)). A page built
without those files reads the files that the user chooses.

The page is for research and visualization only. It is not official
information, and not an earthquake forecast.

## Building

Building requires Node.js 26 or later, the Rust target
`wasm32-unknown-unknown`, and the `wasm-bindgen` command at the same version
as the `wasm-bindgen` crate pinned in `Cargo.lock`. If `wasm-bindgen` is
missing or its version does not match, `npm run wasm` prints the command to
install the required version and exits.

```sh
rustup target add wasm32-unknown-unknown
cd web
npm install
npm run build
```

`npm run build` builds the WebAssembly module into `src/wasm/`, checks the
types, and writes the page to `dist/`. Other scripts:

- `npm run dev`: serves the page with live reloading. Run `npm run wasm`
  first.
- `npm test`: runs the tests. Run `npm run wasm` first.
- `npm run lint` and `npm run typecheck`: check the style and the types.

The tests include a check of the WebAssembly module using the synthetic model
in [tests/fixtures/bundle](../tests/fixtures/bundle): its predictions must
match `expected.csv` bit for bit, just as the predictions of the Rust library
and the Python binding do. Two NaN values count as equal. The tests use the
module in `src/wasm/`, so after changing the core or `crates/shindo-est-wasm`,
rebuild it:

```sh
npm run wasm && npm test
```

Continuous integration runs these tests in the `web` job of
[.github/workflows/ci.yml](../.github/workflows/ci.yml).

## Opening the page

The page must be served over HTTP or HTTPS: browsers do not load its scripts
and its WebAssembly module from a file opened directly. Any static file server
works, such as Python's built-in HTTP server. From the repository root:

```sh
python3 -m http.server --bind 127.0.0.1 8000 --directory web/dist
```

Then open `http://127.0.0.1:8000/` in a browser. The built `dist/` directory
can be copied to another computer and served there in the same way; that
computer needs neither Node.js nor Rust.

## Data served with the page

`npm run fetch-release` downloads the files of the GitHub release that
[release.json](release.json) names into `public/data/`, and `npm run build`
then copies them into `dist/data/`. `release.json` specifies the repository,
the tag, and the expected SHA-256 hash of each file to download. The script
puts the files in `public/data/` only after every file matches its hash, and
removes the directory if any step fails, so that a build never serves files
left from an earlier fetch.

When the page opens, it reads `data/index.json`, which names the files in
`data/`:

```json
{
  "format": "shindo-est-data-1",
  "model": "model.bin",
  "stations": "code_p.dat",
  "stationListDate": "2026-10-06",
  "quakes": ["20260728162715.json", "20260420165258.json"]
}
```

The page loads the model, the station list, and the quake files as if they
had been chosen in the fields. It opens on the quake `20260728162715` if it is
in the list, and otherwise on the first quake listed. A model or station list
chosen or dropped afterwards replaces the loaded one. A quake file is added to
the list, replacing only a quake with the same ID, and the displayed quake
changes only when it is replaced. `stationListDate` is the date of the station
list: in `Scenario` mode, the stations in operation now are those in operation
on that date, and the page shows the date. Without `data/index.json`, the page
waits for files to be chosen. `npm run build` copies whatever `public/data/`
holds, so to build a page without the release files, remove `public/data/`
first. To serve different data, publish a release containing the files and an
`index.json`, and change the tag and the SHA-256 hashes in `release.json` to
those of that release.

A quake file gives the epicenter name in Japanese in `epicenter_name` and may
give it in English in `epicenter_name_en`. The English names in the release
come from the
[epicenter dictionary](https://www.data.jma.go.jp/multi/data/dictionary/epi.json)
used by the JMA
[multilingual earthquake information](https://www.data.jma.go.jp/multi/quake/index.html?lang=en)
page, with consecutive spaces collapsed and leading and trailing spaces
removed.

## Base map data

The map is drawn from four files in `public/map/`, which `npm run map` writes
and `npm run build` copies into `dist/map/`:

- `land.geojson`: the land as a single geometry without attributes.
- `borders.geojson`: the lines between areas (`kind` is `area`) and between
  prefectures (`kind` is `prefecture`).
- `sources.json`: the version and the SHA-256 hash of each source file.
- `NOTICE.txt`: the sources, their license terms, and how the data were
  modified.

The files are committed, so building the page does not require the source
data. To regenerate the files, download `20240520_AreaForecastLocalE_GIS.zip`
(earthquake information, subdivided areas) and
`20190125_AreaInformationPrefectureEarthquake_GIS.zip` (earthquake
information, prefectures) from the JMA page of GIS data of forecast areas
(https://www.data.jma.go.jp/developer/gis.html). Extract each into a folder in
`map-source/` that has the name of the zip file without `.zip`, and run:

```sh
npm run map
```

`map-source/` is ignored by git. To read the folders from another directory,
run `npm run map -- --source <directory>`.

The script reads the version of each source from the date at the start of its
folder name and records it in `sources.json` with the hashes. A source file
whose hash differs from the recorded one is logged but not rejected, because
JMA updates the data; the change also appears in `git diff`. If a source does
not have the expected number of features, the script stops. It writes the
four files to a temporary directory and replaces `public/map/` only after
every check passes, so a failed run leaves the previous files as they were.

When JMA publishes a new version, replace the old folder in `map-source/` with
the new one; the script stops if it finds more than one folder for the same
dataset. The version is also written by hand in a few places, which need
updating: the dates in the base map credit in `index.html`, the folder names in
the "Base map data" section of the root [NOTICE](../NOTICE), and the zip file
names above. If the new data have a different number of shapes or area codes,
also update `EXPECTED` in `scripts/build-map.js`; otherwise the script stops.

## Deploying

The workflow [.github/workflows/deploy.yml](../.github/workflows/deploy.yml)
runs `npm run fetch-release` and `npm run build` for pull requests, pushes
to `main`, and manual runs. On `main`, it then deploys `dist/` to Cloudflare
Workers with `npm run deploy` (`wrangler deploy`), using the secrets
`CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` of the `production`
environment. [wrangler.jsonc](wrangler.jsonc) serves `dist/` as static
assets, with no Worker script, on the domain `shindo-est.oruponu.net`, and
[public/_headers](public/_headers) sets how long browsers cache the files in
`data/`.

## Files to choose

The page reads four kinds of files, chosen in the fields on the left or
dropped anywhere on the page:

- Model: a model file, such as the `model.bin` produced by following the
  steps for `training.final build` in
  [training/README.md](../training/README.md).
- ARV table: `arv.csv` from `training.arv`. A model whose `arv_source`
  starts with `none` ([docs/model-format.md](../docs/model-format.md)) does
  not need one: the page assigns an ARV of 1.0 to every station, indicates
  in the field that the table is not needed, and omits the ARV from station
  popups.
- Station list: `code_p.dat`, extracted from the JMA `code_p.zip`. The page
  does not read ZIP files.
- Quakes: one or more quake files from `training.replay`. The page lists
  them; choosing one fills in the hypocenter and magnitude fields and runs
  the prediction.

A dropped file is placed in a field according to its name and content: a
`.bin` file is a model, a `.dat` file a station list, a file whose first
line is `number,arv` an ARV table, and JSON whose `format` is
`shindo-est-quake-1` a quake file. Files that match no field, or that
cannot be read to tell which field they belong to, are listed below
`Files`. So are files dropped together for the same model, ARV table, or
station list field, each of which takes only one file. The same goes for
dropped files whose destination field receives a manually chosen file while
the dropped files are being read. None of these files is loaded. A file
placed in a field is loaded as if it had been chosen there, and the field
shows the result.

## Modes

In `Past quake` mode, the page predicts intensity classes for stations that
were in operation at the origin time of the quake and have an ARV (if the
model uses ARV). It shows stations with a predicted intensity class of 1 or
higher on the left map and the observed intensity classes on the right map,
and compares the classes at stations that have both. Editing the hypocenter
or magnitude triggers a new prediction but stops the comparison, as the
prediction is then no longer for the observed quake.

In `Scenario` mode, the page predicts intensity classes for the hypocenter
and magnitude entered in the fields, at stations that are in operation now
according to the station list and have an ARV (if the model uses ARV). It
needs only the model, the ARV table (if the model uses ARV), and the station
list. It shows only the predicted map and predicts once all four values
(latitude, longitude, depth, and magnitude) are entered. Each mode keeps its
own values in these fields.

In both modes, `Download CSV` saves the prediction inputs and outputs for
each station, and `Time 20 runs` reports the median time of 20 predictions
after 3 warm-up runs.

[fixtures/](fixtures/) holds files of fictional data for trying the page
without real data; use them with the synthetic model in
[tests/fixtures/bundle](../tests/fixtures/bundle).

## Sources

Hypocenters, seismic intensities, and stations: Japan Meteorological Agency
(edited). ARV: derived from the Cabinet Office's seismic intensity
increments. Base map: Japan Meteorological Agency,
[GIS data of forecast areas](https://www.data.jma.go.jp/developer/gis.html),
edited, under the
[Public Data License (Version 1.0)](https://www.digital.go.jp/resources/open_data/public_data_license_v1.0);
see [public/map/NOTICE.txt](public/map/NOTICE.txt). The page shows these
sources and the source recorded in each quake file; it hides the ARV
source while a model that does not use ARV is loaded.

The built page bundles MapLibre GL JS (BSD-3-Clause), the Noto Sans and Noto
Sans JP fonts (OFL-1.1), the code generated by wasm-bindgen (MIT or
Apache-2.0), and other third-party code. Their license notices are in
[public/THIRD-PARTY-NOTICES.txt](public/THIRD-PARTY-NOTICES.txt), which the
build copies into `dist/`; the build also copies this project's
[LICENSE](../LICENSE) as `dist/LICENSE.txt`. The page links to the notices,
and the sources of the release files are listed in [NOTICE](../NOTICE).
