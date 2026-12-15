# Web page

This page runs the model in the browser using WebAssembly. For past quakes, it
shows the observed intensity classes, the model's predictions, and estimates
from an attenuation relation on side-by-side maps. It can also predict
intensities for a hypocenter that the user enters.

All processing takes place in the browser: files you load are never sent to a
server. The demo page at https://shindo-est.oruponu.net automatically loads
files from a data release when it opens (see [Data served with the
page](#data-served-with-the-page)). You can also load your own files on top of
the published data (see [Reading your own files](#reading-your-own-files)).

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
  "quakes": ["20261108010434.json", "20261101071501.json", "..."]
}
```

The page loads the model, the station list, and the quake files, and opens on
the quake `20260728162715` if it is in the list, and otherwise on the first
quake listed. `stationListDate` is the date of the station list: for a
hypocenter that the user enters, the page predicts at the stations in
operation on that date and shows the date. The data release has no ARV table,
so both methods use an ARV of 1.0 at every station. Without `data/index.json`,
the page only says that no data is available. `npm run build` copies whatever
`public/data/` holds, so to build a page without the release files, remove
`public/data/` first. To serve different data, publish a release containing
the files and an `index.json`, and change the tag and the SHA-256 hashes in
`release.json` to those of that release.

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
updating: the dates in `sourcesBaseMapData` in both files in `src/locales/`,
the folder names in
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

## What the page shows

For a past quake, the page shows three synchronized maps: the observed
intensity classes, the model's predictions, and the attenuation relation's
estimates. On narrow screens, you can switch between the maps using tabs.
The maps show the stations with an intensity of 1 or higher. Both methods
predict at the stations that were in operation at the origin time of the
quake.

A table below the maps gives three percentages for each method:

- `Same class`: the percentage of stations where the predicted class matches
  the observed one.
- `Felt caught`: among stations that recorded an intensity of 1 or higher,
  the percentage for which the method also predicts an intensity of 1 or
  higher.
- `False alarms`: the percentage of stations predicted to reach an intensity
  of 1 or higher that have no record.

When both methods are available, `Same class` and `Felt caught` include only
stations with an observation and predictions from both methods. The same set
of stations is used even when the attenuation relation's map is hidden. The
`False alarms` percentage is calculated over all the stations the method
predicts will reach an intensity of 1 or higher. A note under the table says
which stations the percentages cover.
`Breakdown and stations` breaks the comparison down for each method. The first
table counts the stations by how many classes the prediction is below or above
the observed class. The second gives, for the thresholds 1, 4, 5-, 5+, and 6-,
the percentage of stations predicted to reach or exceed the threshold among
those that recorded an intensity at or above it, along with the counts behind
each percentage. The third shows how many stations each method predicts will
reach an intensity of 1 or higher, how many of those stations have no record,
and how many are predicted to reach 5+ or higher. A list of the stations
observed or predicted at 1 or higher can be searched by name. Choosing a
station marks it on every map, and choosing a count or percentage shows only
the corresponding stations.

Quakes from 2004 to 2024 fall within the published model's training period
and are listed separately from later quakes. A note explains that these
quakes cannot be used to assess the model's accuracy on unseen quakes. The
last year of the training period is defined by `TRAINING_END_YEAR` in
`src/picker.ts`.

For a hypocenter that the user enters, the page predicts intensities at the
stations in operation on the date of the station list. It shows a map for
each method, along with the maximum intensity class and the number of
stations with a predicted intensity of 1 or higher and of 5+ or higher. No
comparison with observations is shown.

The page uses the attenuation relation of Si and Midorikawa (1999) with the
coefficient for crustal quakes, and the conversion to instrumental intensity
of Midorikawa et al. (1999). See `src/equation.ts` for details.

The page applies the relation to any hypocenter at a depth of 150 km or less,
even outside the range of the data from which it was derived, and shows how
many stations fall within that range. For hypocenters deeper than 150 km, the
page skips the relation and compares only the model's predictions with the
observations. The `Methods` dialog explains the methods and the comparison
on the page.

On the first visit, the page opens an `About this page` dialog explaining
that the page is a demo for verifying the method and that its predicted
intensities are not official information from the Japan Meteorological Agency
and are not intended for disaster prevention. The dialog can be closed only
by pressing its button. The browser remembers that the button was pressed, so
the dialog does not open automatically on subsequent visits. The
`About this page` button in the footer reopens it.

`Data and settings` opens a dialog where you can set the model's prediction
offset to 0 or +0.2 and view the data currently in use. The offset is added to
the instrumental intensity estimated by the model's regressor, so an offset of
+0.2 also increases the probability that the quake is felt at each station.
For the quake or hypocenter shown, the dialog saves the model's inputs and
predictions for each station as a CSV file. It also times 20 predictions after
3 warm-up runs and reports the median.

## Languages

The page uses the language specified by the `lang` query parameter, falling
back to the previously selected language and then to Japanese. It does not use
the browser's language setting. The button at the top switches the language,
saves the choice in `localStorage` under `shindo-est-lang`, and sets `?lang=`
in the URL without reloading. The text for each language is in `src/locales/`:
`ja.ts` and `en.ts` implement `Messages` in `src/messages.ts`.
`src/locales/ja.ts` is the only file in the repository written in Japanese.

## Reading your own files

`Use your own data` in the `Data and settings` dialog loads four kinds of
files, chosen there or dropped anywhere on the page, which opens the dialog:

- Model: a model file, such as the `model.bin` produced by following the
  steps for `training.final build` in
  [training/README.md](../training/README.md).
- ARV table: `arv.csv` from `training.arv`.
- Station list: `code_p.dat`, extracted from the JMA `code_p.zip`. The page
  does not read ZIP files.
- Quakes: one or more quake files from `training.replay`.

The page identifies each file by its name and contents:

- A `.bin` file is a model.
- A `.dat` file is a station list.
- A file whose first line is `number,arv` is an ARV table.
- A JSON file whose `format` is `shindo-est-quake-1` is a quake file.

The dialog shows whether each file was loaded and, if not, why.

A newly loaded model, ARV table, or station list replaces the one in use. If
a model uses ARV and no ARV table is available, the page keeps using the
current model until an ARV table is loaded.

When the model uses ARV, both methods take each station's ARV from the table
and exclude the stations missing from it, and the dialog shows how many
stations were excluded. When the model's `arv_source` starts with `none`
([docs/model-format.md](../docs/model-format.md)), both methods use an ARV of
1.0 at every station, whether or not an ARV table is loaded.

For a hypocenter that the user enters, the page uses the stations marked as
operational in the loaded station list.

Each quake file adds a quake to the list, replacing any quake with the same
ID, and the page shows the first quake loaded. `Back to the public data`
restores the data served with the page.

[fixtures/](fixtures/) contains files with fictional data for trying the page
without real data; use them with the synthetic model in
[tests/fixtures/bundle](../tests/fixtures/bundle).

## Sources

Hypocenters, seismic intensities, and stations: Japan Meteorological Agency
(edited). Base map: Japan Meteorological Agency,
[GIS data of forecast areas](https://www.data.jma.go.jp/developer/gis.html),
edited, under the
[Public Data License (Version 1.0)](https://www.digital.go.jp/resources/open_data/public_data_license_v1.0);
see [public/map/NOTICE.txt](public/map/NOTICE.txt). The page lists these
sources in its `Sources and licenses` dialog, with a link to the model card.
An ARV table from `training.arv` is derived from the Cabinet Office's seismic
intensity increments; the page does not include an ARV table.

The built page bundles MapLibre GL JS (BSD-3-Clause), the Noto Sans and Noto
Sans JP fonts (OFL-1.1), the code generated by wasm-bindgen (MIT or
Apache-2.0), and other third-party code. Their license notices are in
[public/THIRD-PARTY-NOTICES.txt](public/THIRD-PARTY-NOTICES.txt), which the
build copies into `dist/`; the build also copies this project's
[LICENSE](../LICENSE) as `dist/LICENSE.txt`. The page links to the notices,
and the sources of the release files are listed in [NOTICE](../NOTICE).
