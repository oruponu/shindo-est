# Web page

This page runs shindo-est models in the browser using WebAssembly. For past
quakes, it shows the observed intensity classes, the predictions of one or more
models, and estimates from an attenuation relation on side-by-side maps. It can
also predict intensities for a hypocenter that the user enters.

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
types, and writes the page to `dist/`. To include the published data, run
`npm run fetch-release` before it (see
[Data served with the page](#data-served-with-the-page)). Other scripts:

- `npm run dev`: serves the page with live reloading. Run `npm run wasm`
  first.
- `npm test`: runs the tests. Run `npm run wasm` first.
- `npm run lint` and `npm run typecheck`: check the style and the types. Run
  `npm run wasm` before the type check.

The tests include a check of the WebAssembly module using the synthetic models
in [tests/fixtures/bundle](../tests/fixtures/bundle) and
[tests/fixtures/station-term-bundle](../tests/fixtures/station-term-bundle): the
predictions of each must match its `expected.csv` bit for bit, just as those of
the Rust library and the Python binding do. Two NaN values count as equal. The
tests use the module in `src/wasm/`, so after changing the core or
`crates/shindo-est-wasm`, rebuild it:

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

`npm run fetch-release` downloads files from the GitHub release specified in
[release.json](release.json) into `public/data/`. `npm run build` then copies
them into `dist/data/`. `release.json` specifies the repository, the tag, and
the expected SHA-256 hash of each file to download. The script puts the files in
`public/data/` only after every file matches its hash. If any step fails, it
removes the directory, so that a build does not serve files left from an earlier
fetch. It prints a warning if the directory cannot be removed.

When the page opens, it reads `data/index.json`, which names the files in
`data/`:

```json
{
  "format": "shindo-est-data-2",
  "models": [
    {
      "id": "station-term",
      "file": "station-term.bin",
      "name": {"ja": "Station model (ja)", "en": "Model (station terms)"},
      "shown": true
    },
    {
      "id": "no-arv",
      "file": "no-arv.bin",
      "name": {"ja": "No-ARV model (ja)", "en": "Model (no ARV)"},
      "shown": false
    }
  ],
  "stations": "code_p.dat",
  "stationListDate": "2026-10-06",
  "quakes": ["20261108010434.json", "20261101071501.json", "..."]
}
```

Every field is required:

- `format`: `shindo-est-data-2`.
- `models`: the models, in the order the page offers them. There is at least
  one, and at least one has `shown` set to `true`.
  - `id`: lower-case letters, digits, and hyphens. No two models share an ID,
    and `local` is reserved for a model read from a file.
  - `file`: the model file.
  - `name`: the name of the model in Japanese (`ja`) and in English (`en`),
    neither empty. The example has a placeholder in place of each Japanese
    name.
  - `shown`: whether a first visit shows the model. At most the first two such
    models get a map.
- `stations`: the station list.
- `stationListDate`: the date of the station list as `YYYY-MM-DD`. For a
  hypocenter that the user enters, the page shows this date and predicts at the
  stations that the list marks as in operation.
- `quakes`: the quake files, at least one.

A file name may contain only ASCII letters, digits, `.`, `_`, and `-`, and may
not be just `.` or `..`. The page rejects an index that breaks one of these
rules and says which field is wrong.

When the page opens, it loads the station list and the quake files, and shows
the quake `20260728162715` if it is listed, or else the first quake listed. It
loads each model when a map first shows it, and then keeps it in memory. The
data release has no table of the site amplification (ARV), so the page rejects a
served model that uses the ARV. With only the served data, every method
therefore takes an ARV of 1.0 at every station. Without `data/index.json`, the
page only says that no data is available. `npm run build` copies whatever
`public/data/` holds, so to build a page without the release files, remove
`public/data/` first. To serve different data, publish a release containing the
files and an `index.json`, and change the tag, the file names, and the SHA-256
hashes in `release.json` to those of that release.

A quake file gives the epicenter name in Japanese in `epicenter_name` and may
give it in English in `epicenter_name_en`. The English names in the release
come from the
[epicenter dictionary](https://www.data.jma.go.jp/multi/data/dictionary/epi.json)
used by the JMA
[multilingual earthquake information](https://www.data.jma.go.jp/multi/quake/index.html?lang=en)
page, with consecutive spaces collapsed and leading and trailing spaces
removed.

## Base map data

`npm run map` writes four files to `public/map/`, and `npm run build` copies
them into `dist/map/`. The map is drawn from the first two:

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
information, prefectures) from the JMA page on GIS data of forecast areas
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
runs `npm run fetch-release` and `npm run build` when a pull request to `main` or
a push to `main` changes any of the files listed in the workflow, and also when
the workflow is started by hand. On `main`, it then deploys `dist/` to
Cloudflare Workers with `npm run deploy` (`wrangler deploy`), using the secrets
`CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` of the `production`
environment.
[wrangler.jsonc](wrangler.jsonc) serves `dist/` as static assets, with no Worker
script, on the domain `shindo-est.oruponu.net`, and
[public/_headers](public/_headers) sets how long browsers cache the files in
`data/`.

## What the page shows

The page shows one to four maps side by side, which move together. Each map
shows one of the following. Several served models can be on the maps at once,
but each model or method appears only once:

- the observed intensity classes
- the predictions of a served model
- the predictions of a model read from a file
- the estimates of the attenuation relation

A first visit shows the observed classes, the first two served models that
`index.json` marks as `shown` (or the only one), and the attenuation relation.
The controls in the heading of each map choose what the map shows, move it left
or right, and close it. A button beside the headings adds a map. When only one
map is left, it cannot be closed. On narrow screens, the page shows one map at a
time, and tabs switch between the maps. The maps show the stations with an
intensity of 1 or higher. All methods predict at the stations that the quake
file lists as in operation at the origin time and that are in the station list.

The browser keeps the chosen maps and their order in `localStorage` under
`shindo-est-maps-v1`. It stores them when the user changes them, except while a
model read from a file is in use. A map that cannot be shown for the present
quake or hypocenter is hidden and keeps its place: the observed classes for an
entered hypocenter, and the attenuation relation for a hypocenter deeper than
150 km. If this hides every chosen map, the page shows the first model.

A table below the maps gives three percentages for each method on a map other
than the observed one:

- `Same class`: the percentage of stations where the predicted class matches
  the observed one.
- `Misses`: among stations that recorded an intensity of 1 or higher, the
  percentage for which the method predicts an intensity below 1.
- `False alarms`: the percentage of stations predicted to reach an intensity
  of 1 or higher that have no record.

`Same class` and `Misses` are calculated using only stations with an
observation, a prediction from every model shown, and a prediction from the
attenuation relation. The relation counts even when its map is closed. When the
relation is not computed for a quake, the stations need an observation and a
prediction from every model shown. Showing or closing a model can therefore
change the stations compared. The `False alarms` percentage is calculated over
all the stations the method predicts will reach an intensity of 1 or higher. A
note under the table says which stations the percentages cover.

`Breakdown and stations` breaks the comparison down for each method. The first
table counts the stations by the difference between the predicted and the
observed class. The second shows the capture rates for the thresholds 1, 4, 5-,
5+, and 6-, along with the counts behind them. The capture rate is the
percentage of stations predicted at or above the threshold among the compared
stations that recorded an intensity at or above it. The third shows how many
stations each method predicts will reach an intensity of 1 or higher, how many
of those stations have no record, and how many are predicted to reach 5+ or
higher. A list of the stations at 1 or higher on any map can be searched by
name. Choosing a station marks it on every map. Choosing a count or percentage
lists only the corresponding stations and fades the others on the maps. Choosing
a capture rate lists all the stations it is calculated over, whether or not they
were predicted to reach the threshold.

Quakes from 2004 to 2024 fall within the published models' training period
and are listed separately from later quakes. A note explains that these
quakes cannot be used to assess accuracy on unseen quakes. The
last year of the training period is defined by `TRAINING_END_YEAR` in
`src/picker.ts`.

For a hypocenter that the user enters, the page predicts intensities at the
stations that the station list marks as in operation. For each method on a map,
it gives the maximum predicted class, the number of stations predicted at 1 or
higher, and the number predicted at 5+ or higher. No comparison with
observations is shown.

The page uses the attenuation relation of Si and Midorikawa (1999) with the
coefficient for crustal quakes, and the conversion to instrumental intensity
of Midorikawa et al. (1999). See `src/equation.ts` for details.

The page applies the relation to any hypocenter at a depth of 150 km or less,
even outside the range of the data from which it was derived, and shows how
many stations fall within that range. For hypocenters deeper than 150 km, the
page skips the relation, and for a past quake it compares only the models'
predictions with the observations. The `Methods` dialog explains the methods and
the comparison on the page.

On the first visit, the page opens an `About this page` dialog explaining
that the page is a demo for verifying the method and that its predicted
intensities are not official information from the Japan Meteorological Agency
and are not intended for disaster prevention. The dialog can be closed only
by pressing its button. The browser remembers that the button was pressed, so
the dialog does not open automatically on subsequent visits. The
`About this page` button in the footer reopens it.

`Data and settings` opens a dialog where you can set the offset of the models'
predictions to 0 or +0.2 and view the data currently in use, including the name
and the `model_id` of each loaded model. The offset is added to the instrumental
intensity estimated by each model's regressor. An offset of +0.2 also raises the
probability that the quake is felt at each station. The offset does not apply to
the attenuation relation. The dialog also times each model on a map, predicting
at all the stations 20 times after 3 warm-up runs, and reports the median time
of a run.

For the quake or hypocenter shown, the dialog saves the station inputs and the
predictions of the models on the maps as a CSV file, one row per model and
station, with the models in the order of their maps. The columns are:

- `model`: the ID of a served model in `index.json`, or `local` for a model read
  from a file.
- `model_id`: the `model_id` in the model's manifest
  ([docs/model-format.md](../docs/model-format.md)). If a spreadsheet could take
  it for a formula, the page puts an apostrophe in front: this applies when its
  first character, apart from white space, is `=`, `+`, `-`, `@`, or the
  full-width form of one of these.
- `number`: the station number.
- `latitude`, `longitude`, `arv`: the position and the ARV of the station, as
  given to the model.
- `station_term`: the station term given to the model, 0 for a model without
  station terms or a station not in its table.
- `status`: 0 for a prediction, 1 for out of scope, and 2 for an invalid input.
- `intensity_class`: 0 (below 1), 1 to 4, 5 (5-), 6 (5+), 7 (6-), 8 (6+), or 9
  (7), and -1 without a value.
- `instrumental`, `probability`: the instrumental intensity and the probability
  of being felt, with the offset applied.
- `regression`: the regressor's instrumental intensity before the offset.

A missing value is written as `NaN`, except for a missing `intensity_class`,
which is -1.

## Languages

The page uses the language specified by the `lang` query parameter, falling
back to the previously selected language and then to Japanese. It does not use
the browser's language setting. The button at the top switches the language,
saves the choice in `localStorage` under `shindo-est-lang`, and sets `?lang=`
in the URL without reloading. The text for each language is in `src/locales/`:
`ja.ts` and `en.ts` implement `Messages` in `src/messages.ts`.
`src/locales/ja.ts` is the only file in the repository written in Japanese.

## Reading your own files

Once the page has loaded its served data, you can load your own files under
`Use your own data` in the `Data and settings` dialog. You can also drop them
anywhere on the page, and the dialog opens by itself. The page reads four kinds
of files:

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

A model read from a file joins the served models as `Loaded model`. It takes
the place of the first model on the maps, or gets a new map when the maps have
no model. If `Loaded model` is already on a map, a new model file replaces it
there. An ARV table or a station list replaces the one in use. If a model uses
the ARV and no ARV table is available, the page does not use the model until an
ARV table is loaded.

A model with station terms takes the term of each station from its own table.
When the model read from a file uses the ARV, every method takes each station's
ARV from the loaded ARV table and excludes the stations missing from it. The
dialog shows how many stations were excluded. A model does not use the ARV if it
has station terms or if its `arv_source` starts with `none`
([docs/model-format.md](../docs/model-format.md)). When the model read from a
file does not use the ARV, every method uses an ARV of 1.0 at every station,
whether or not an ARV table is loaded.

For a hypocenter that the user enters, the page uses the stations marked as
operational in the loaded station list.

Each quake file adds a quake to the list, replacing any quake with the same
ID, and the page shows the first quake loaded. `Back to the public data`
restores the data served with the page and the maps shown before a model from a
file was first used.

[fixtures/](fixtures/) contains files with fictional data for trying this out.
Use them with the synthetic model in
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
