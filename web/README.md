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
- `npm test`: runs the tests.
- `npm run lint` and `npm run typecheck`: check the style and the types.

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

The page reads four kinds of files, chosen in the fields on the left:

- Model: a model file, such as the `model.bin` produced by following the
  steps for `training.final build` in
  [training/README.md](../training/README.md).
- ARV table: `arv.csv` from `training.arv`.
- Station list: `code_p.dat`, extracted from the JMA `code_p.zip`. The page
  does not read ZIP files.
- Quakes: one or more quake files from `training.replay`. The page lists
  them; choosing one fills in the hypocenter fields and runs the prediction.

## Modes

In `Past quake` mode, the page predicts intensity classes for stations that
were in operation at the origin time of the quake and have an ARV. It shows
stations with a predicted intensity class of 1 or higher on the left map and
the observed intensity classes on the right map, and compares the classes at
stations that have both. Editing the hypocenter triggers a new prediction
but stops the comparison, as the prediction is then no longer for the
observed quake.

In `Scenario` mode, the page predicts intensity classes for the hypocenter
entered in the fields, at stations that have an ARV and are in operation now
according to the station list. It needs only the model, the ARV table, and
the station list, shows the predicted map alone, and predicts once all four
hypocenter values are entered. Each mode keeps its own hypocenter values.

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
these sources and the source recorded in each quake file.

The built page bundles MapLibre GL JS (BSD-3-Clause) and the code generated
by wasm-bindgen (MIT or Apache-2.0). Publishing `dist/` would require
including their license notices.
