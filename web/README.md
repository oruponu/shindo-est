# Web page

A page that runs the model in the browser using WebAssembly and shows the
predicted intensity class of each station on a map, alongside the intensity
classes observed in a past quake. Everything runs on the computer that opens
the page: the files it reads are not sent anywhere. The page is meant to be
run locally and is not published.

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
match `expected.csv` bit for bit, as those of the Rust library and the Python
binding do; two NaN values count as equal. The tests use the module in
`src/wasm/`, so after changing the core or `crates/shindo-est-wasm`, rebuild it:

```sh
npm run wasm && npm test
```

Continuous integration runs these tests in the `web` job of
[.github/workflows/ci.yml](../.github/workflows/ci.yml).

## Opening the page

The page must be served over HTTP: browsers do not load its scripts and its
WebAssembly module from a file opened directly. Any static file server works,
such as Python's built-in HTTP server. From the repository root:

```sh
python3 -m http.server --bind 127.0.0.1 8000 --directory web/dist
```

Then open `http://127.0.0.1:8000/` in a browser. The built `dist/` directory
can be copied to another computer and served there in the same way; that
computer needs neither Node.js nor Rust. The computer must be online for the
map to appear, because the base map tiles are loaded from the GSI website.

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
  them; choosing one fills in the hypocenter fields and runs the prediction.

A dropped file is placed in a field according to its name and content: a
`.bin` file is a model, a `.dat` file a station list, a file whose first
line is `number,arv` an ARV table, and JSON whose `format` is
`shindo-est-quake-1` a quake file. Files that match no field, or that
cannot be read to tell which field they belong to, are listed below
`Files`. So are files dropped together for the same model, ARV table, or
station list field, each of which takes only one file. The same goes for
files whose destination field receives a manually chosen file while they
are being placed. None of these files is loaded. A file placed in a field
is loaded as if it had been chosen there, and the field shows the outcome.

## Modes

In `Past quake` mode, the page predicts intensity classes for stations that
were in operation at the origin time of the quake and have an ARV (if the
model uses ARV). It shows stations with a predicted intensity class of 1 or
higher on the left map and the observed intensity classes on the right map,
and compares the classes at stations that have both. Editing the hypocenter
triggers a new prediction but stops the comparison, as the prediction is
then no longer for the observed quake.

In `Scenario` mode, the page predicts intensity classes for the hypocenter
entered in the fields, at stations that are in operation now according to
the station list and have an ARV (if the model uses ARV). It needs only
the model, the ARV table (if the model uses ARV), and the station list.
It shows only the predicted map and predicts once all four hypocenter
values are entered. Each mode keeps its own hypocenter values.

In both modes, `Download CSV` saves the prediction inputs and outputs for
each station, and `Time 20 runs` reports the median time of 20 predictions
after 3 warm-up runs.

[fixtures/](fixtures/) holds fictional files for trying the page without real
data; use them with the synthetic model in
[tests/fixtures/bundle](../tests/fixtures/bundle).

## Sources

Hypocenters, seismic intensities, and stations: Japan Meteorological Agency
(edited). ARV: derived from the Cabinet Office's seismic intensity
increments. Base map:
[GSI Tiles](https://maps.gsi.go.jp/development/ichiran.html). The page shows
these sources and the source recorded in each quake file; it hides the ARV
source while a model that does not use ARV is loaded.

The built page bundles MapLibre GL JS (BSD-3-Clause) and the code generated
by wasm-bindgen (MIT or Apache-2.0). Publishing `dist/` would require
including their license notices.
