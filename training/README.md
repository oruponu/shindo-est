# Training

The `training` package builds training data from public sources, compares
variants of the training settings, evaluates the selected settings once, and
trains the model that `shindo-est pack` turns into a model file.
[docs/model-card.md](../docs/model-card.md) describes the two published models.
Both were trained without ARV as described below, and one of them uses the
station term. The last section of the model card outlines the model trained with
ARV. The ARV values used in that model are derived from the Cabinet Office's
seismic intensity increments.

The settings are compared on earthquakes from 2004 to 2019 at stations with
an ARV. About 20% of the stations are held out from training, allowing
separate evaluation on training and held-out stations. The dataset also
includes earthquakes from 2020 to 2024, which are excluded from the
comparison and reserved for a final evaluation.

Training and evaluation at every stage leave out the suspicious unfelt
rows of earthquakes shallower than 150 km: an unfelt row is suspicious when
another station within 20 km recorded an instrumental intensity of 2.5 or
more, which suggests that the unfelt station may have been out of
operation. The largest prediction for each earthquake is still taken over
every station that has an ARV and was in operation, including the stations
whose rows were left out.

## Requirements

- Linux or macOS. The times below were measured on a Mac mini (Apple M4, 10
  cores, 16 GB).
- Python 3.15.
- Rust, to build the `shindo_est` extension.
- On macOS, Homebrew's `libomp`, which LightGBM loads:

  ```sh
  brew install libomp
  ```

Run every command from the repository root. Create the virtual environment
and install the pinned dependencies and the extension:

```sh
python3.15 -m venv training/.venv
training/.venv/bin/python -m pip install -r training/requirements.txt
training/.venv/bin/python -m pip install ./crates/shindo-est-py
```

The extension is built from the repository when it is installed. Install it
again after changing the core or `crates/shindo-est-py`. Before computing
features, the commands check the features that the installed extension
computes against `tests/fixtures/bundle/expected.csv`, and raise
`StaleExtensionError` if they differ.

To run the tests:

```sh
training/.venv/bin/python -m unittest discover -s training/tests -t .
```

## Sources and terms

The source files and the data, models, and results generated from them go
under `training/data/`, which git ignores.

- Do not commit or redistribute the source files. The Cabinet Office's terms
  forbid distributing copies of the data.
- Do not distribute `arv.csv` or `dataset.npz`. They hold values taken from
  the sources for each station.
- The models, including those packed in a model file, are trained on the
  dataset and may contain split thresholds derived from ARV values. The
  predictions are probabilities and intensities computed by the models, and
  `results.md` and `results.json` hold aggregate measures. The Cabinet
  Office's terms allow distributing products edited from the data, citing
  the study group named below.
  `dataset-summary.json` holds counts taken only from the JMA files, some of
  them for each station. Check that these files comply with the terms before
  publishing them.

| Source | Files | Place |
|---|---|---|
| JMA seismic intensity bulletin and station list | `i2004.zip` to `i2024.zip`, `code_p.zip` | `training/data/jma/` |
| Cabinet Office, nationwide seismic intensity increments on a 250 m mesh | `to250mr3japan.zip` | `training/data/ground/` |

- **JMA**: `training.sources` fetches the files listed on
  https://www.data.jma.go.jp/eqev/data/bulletin/shindo_e.html. They may be
  used under the Public Data License (Version 1.0), citing the source as
  "Source: Japan Meteorological Agency website (URL of the page)" and,
  when the content is edited, stating so
  (https://www.jma.go.jp/jma/en/copyright.html).
- **Cabinet Office**: download `to250mr3japan.zip` from the dataset
  https://www.geospatial.jp/ckan/dataset/1312 on the G-Spatial Information
  Center website, which requires logging in. The data come from the Cabinet
  Office's study group on the model of earthquakes directly beneath the
  Tokyo metropolitan area. Its terms of use (published on the same page) require
  citing that study group, allow distributing products edited from the data,
  and forbid distributing copies of the data.

Keep the downloaded files unchanged; the ZIP files are read without
extracting them.

## Checking the sources

[`SHA256SUMS`](SHA256SUMS) records the SHA-256 of every source file.
`training.sources fetch`, `training.arv`, and `training.dataset` check the
source files they read against it and stop when one differs, so that a
replaced source does not silently change the data. To check files by hand:

```sh
training/.venv/bin/python -m training.sources verify training/data/ground/to250mr3japan.zip
```

When a check fails:

- If the file was downloaded by hand, download it again; the copy may be
  broken.
- A downloaded JMA file whose SHA-256 differs from the recorded one is left
  as `<name>.part`. If JMA has replaced the file, the data built from it may
  change. To accept the new file, delete the old file, the `.part` file, and
  the line in `SHA256SUMS`, then run `training.sources fetch --record <name>`,
  which downloads the file and records it.
- To accept a new ground data file, delete its line in `SHA256SUMS` and run
  `training.sources record <path>`.

Commit the changed `SHA256SUMS`, since the results depend on it.

## Steps

1. Fetch the JMA files into `training/data/jma/` (about 30 s, 39 MB). Files
   already there are checked, not downloaded again.

   ```sh
   training/.venv/bin/python -m training.sources fetch
   ```

2. Look up each station's ARV in the Cabinet Office's file and write
   `training/data/arv.csv` (about 3 s). Stations outside the first-order
   meshes, or in a mesh without data, get no ARV and are left out.

   ```sh
   training/.venv/bin/python -m training.arv
   ```

3. Build the training data, `training/data/dataset.npz`, and its summary,
   `training/data/dataset-summary.json` (about 4 s, 0.8 GB of memory).

   ```sh
   training/.venv/bin/python -m training.dataset --jma training/data/jma --out training/data/dataset.npz
   ```

   A quake of kind A in the bulletin is a single quake. A quake of kind B is a
   group of quakes close in time that share one set of station records, and
   `training.attribution` keeps the group only when its other hypocenters, the
   members, are unlikely to have contributed much to the shaking at the
   stations.

   A group is left out when a member cannot be read; when a member without a
   magnitude is not within 2 s and 5 km of a hypocenter with a magnitude in the
   group; when the adopted magnitude is not at least 1.0 greater than that of
   every other member with a magnitude; or when a member with a magnitude is
   100 km or more from the adopted epicenter. A member merged under the 2 s and
   5 km rule is not checked further.

   In a group that is kept, a record is left out when the predicted intensity at
   the station of a member with a magnitude is greater than or equal to the
   adopted hypocenter's predicted intensity minus 0.5, using the attenuation
   relation of Si and Midorikawa (1999) only for this screening step. In both
   kinds, a record is also left out when its peak acceleration occurs more than
   5 s before the P wave from the adopted hypocenter could arrive. A station
   with a record left out contributes no row, felt or unfelt. A group, or a
   quake of kind A that has lost a record, is then left out when no record of
   intensity 3 or more remains at a station in `code_p.dat`.

   `dataset-summary.json` also holds `quakes_left_out` and `records_left_out`,
   which count the quakes and records left out by kind and reason, and
   `left_out_strong`, which lists the quakes with a maximum intensity of 5 lower
   or more left out while reading the bulletin or applying these rules, along
   with the reason for each. Review `left_out_strong` after each build, since
   each quake listed there reached intensity 5 lower or more and is missing from
   the training data.

4. Train a model for each variant of the training settings on the `year`
   split, which uses the earthquakes from 2004 to 2016 for training and
   those from 2017 to 2019 for testing. Without `--variant`, `run` trains
   the five default variants in turn: `baseline`, `guard` (the classifier's
   leaf outputs capped), `guard-long` (up to 10,000 trees), `guard-weighted`
   (the regressor's rows weighted by their intensity class), and
   `guard-long-weighted`. Each took 3 to 6 min and used 1.9 GB of memory,
   about 23 min in total.

   ```sh
   training/.venv/bin/python -m training.tuning run --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/tuning
   ```

   Running the command again resumes a stopped run: a variant is skipped
   when its files exist and were made from the same inputs and commit. If the
   working tree has changes, including untracked files, nothing is skipped:
   every selected variant is trained again. Commit or remove the changes
   before running.

   Use `--variant` to train only the named variants, which can include the
   other variants defined in `VARIANTS` in `training/tuning.py`:

   ```sh
   training/.venv/bin/python -m training.tuning run --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/tuning --variant guard
   ```

5. Evaluate the variants, select a hurdle threshold and a logit slope per
   unit of intensity (`logit_per_intensity`) for each, and write `results.md`
   and `results.json` in the same directory (about 2 s). The settings chosen
   from these results and their hurdle values are stored in the constants
   `SETTINGS` and `HURDLE` in `training/final.py`.

   ```sh
   training/.venv/bin/python -m training.tuning report --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/tuning
   ```

6. Evaluate the selected settings once on the earthquakes from 2020 to 2024,
   after training on those from 2004 to 2019 (about 6 min, 1.9 GB of
   memory). The command writes `results.md` and `results.json` in
   `training/data/final/evaluation/` and prints `results.md`.

   ```sh
   training/.venv/bin/python -m training.final evaluate --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/final
   ```

   The earthquakes from 2020 to 2024 are used for evaluation only once.
   `evaluate` records its inputs: the files, the version of `shindo_est`,
   the commit, `SETTINGS`, and `HURDLE`. With the same inputs, it resumes a
   stopped evaluation or prints the results again. If the inputs differ or
   the working tree has changes, including untracked files, it stops
   without writing anything. To run the evaluation again, delete
   `training/data/final/evaluation/`.

7. Train the final model, the one to distribute, on all eligible rows from
   2004 to 2024, including those at held-out stations (about 8 min, 2.6 GB
   of memory). Early stopping on a validation set of 10% of the earthquakes,
   with a cap of 3,000 rounds, determines the number of trees. The models
   are then retrained on all eligible rows with 10% more trees. `build`
   needs a clean working tree and a finished evaluation from the same
   inputs, except for the commit. The version of `shindo_est` may differ in
   only one case: a build with 0.2.0 accepts an evaluation made with 0.1.0
   because the two versions compute identical feature values. It writes
   `classifier.txt`, `regressor.txt`, `manifest.txt`, and `build.json` in
   `training/data/final/model/` and prints `build.json`.

   ```sh
   training/.venv/bin/python -m training.final build --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/final
   ```

8. Pack the model file and print its manifest (a few seconds):

   ```sh
   cargo run --release -p shindo-est-cli -- pack training/data/final/model/manifest.txt training/data/final/model/classifier.txt training/data/final/model/regressor.txt data/slab2/kur.csv data/slab2/izu.csv training/data/final/model/model.bin
   cargo run --release -p shindo-est-cli -- info training/data/final/model/model.bin
   ```

9. Check the model file against the LightGBM models on all candidate
   stations for the earthquakes from 2020 to 2024, about 5.1 million pairs
   (about 4 min, 1.7 GB of memory). The probabilities and the regression
   values must agree within 1e-6, and the displayed intensity classes must
   match. `check` stops if the dataset, the ARV table, or the slab grids
   differ from those in `build.json`, or if the manifest differs from the
   one `build` writes. It writes `check.json` in `training/data/final/model/`
   with the number of pairs, the maximum differences, the size of the model
   file, and the median time to predict the intensities at the stations in
   operation. It then prints `check.json`.

   ```sh
   training/.venv/bin/python -m training.final check --model training/data/final/model/model.bin --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/final
   ```

## Training a model without ARV

A model that does not use ARV is trained the same way, with a table that
assigns an ARV of 1.0 to every station in place of `arv.csv`. Since the
feature `log_arv` is therefore zero for every row, neither model splits on
it, and the model file keeps the same 14 features. The table is written from
`code_p.zip` alone, without the Cabinet Office's data, and has a row for
each station inside the first-order meshes (about 1 s):

```sh
training/.venv/bin/python -m training.arv --uniform
```

It writes `training/data/arv-uniform.csv`. Then:

1. Run steps 4 and 5 for `guard-weighted` alone, with that table and in a
   separate output directory:

   ```sh
   training/.venv/bin/python -m training.tuning run --dataset training/data/dataset.npz --arv training/data/arv-uniform.csv --out training/data/tuning-no-arv --variant guard-weighted
   training/.venv/bin/python -m training.tuning report --dataset training/data/dataset.npz --arv training/data/arv-uniform.csv --out training/data/tuning-no-arv
   ```

2. Store the threshold and the logit slope that `report` selects for
   `guard-weighted` in the `hurdle` field of `PROFILES[NO_ARV]` in
   `training/final.py`, and commit the change. Until this is done, `final`
   refuses to run the profile.

3. Run steps 6 to 9 with `--profile no-arv`. The profile reads
   `training/data/arv-uniform.csv` and writes to `training/data/final-no-arv/`
   unless overridden by `--arv` or `--out`, and `pack` takes the files from
   `training/data/final-no-arv/model/`:

   ```sh
   training/.venv/bin/python -m training.final evaluate --profile no-arv --dataset training/data/dataset.npz
   training/.venv/bin/python -m training.final build --profile no-arv --dataset training/data/dataset.npz
   cargo run --release -p shindo-est-cli -- pack training/data/final-no-arv/model/manifest.txt training/data/final-no-arv/model/classifier.txt training/data/final-no-arv/model/regressor.txt data/slab2/kur.csv data/slab2/izu.csv training/data/final-no-arv/model/model.bin
   training/.venv/bin/python -m training.final check --profile no-arv --model training/data/final-no-arv/model/model.bin --dataset training/data/dataset.npz
   ```

The profile refuses an ARV table with any value other than 1.0. `build`
and `check` also refuse models that split on `log_arv`, and `check`
records the number of splits on `log_arv` for each model in `check.json`.
The manifest's `arv_source` starts with `none`.

## Training a model with the station term

The `station-term` profile replaces the feature `log_arv` in column 10 with
the station term *z*, which measures how much more or less shaking a station
typically records than the stations around it. For each earthquake, the
expected intensity at a station is the weighted mean of the intensities
recorded at other stations within 35 km, adjusted for differences in
attenuation due to distance from the source. The residual is the observed
instrumental intensity minus the expected intensity. Unfelt observations are
assigned an intensity of 0.20. *z* is the weighted mean of the clipped
residuals, shrunk toward zero. Shrinkage is stronger when the total weight is
low, as is often the case for stations with few observations.
`training/station_term.py` gives the full definition.

Computing station terms does not require the Cabinet Office's ARV data. As
with the `no-arv` profile, `final` requires the uniform ARV table described in
the previous section.

To prevent data leakage, station terms are cross-fitted using five folds of
training earthquakes: each training row uses a station term estimated from the
other four folds. During tuning, evaluation, and the early-stopping stage of
`build`, the station terms are computed without the earthquakes used for early
stopping. For the final models, `build` passes all training rows to
`station_term.fit`. The evaluation saves the station terms to
`station-term.npz` alongside the trained models.

1. Tune only the `guard-weighted` variant with the station term, in a separate
   output directory:

   ```sh
   training/.venv/bin/python -m training.tuning run --station-term --dataset training/data/dataset.npz --arv training/data/arv-uniform.csv --out training/data/tuning-station-term --variant guard-weighted
   training/.venv/bin/python -m training.tuning report --station-term --dataset training/data/dataset.npz --arv training/data/arv-uniform.csv --out training/data/tuning-station-term
   ```

2. Store the threshold and the logit slope that `report` selects in the
   `hurdle` field of `PROFILES[STATION_TERM]` in `training/final.py`, and
   commit the change. The current values of 0.35 and 1.5 were selected using
   this method.

3. Once the no-ARV evaluation described in the previous section is complete,
   evaluate the station-term model against the no-ARV baseline:

   ```sh
   training/.venv/bin/python -m training.final evaluate --profile station-term --dataset training/data/dataset.npz
   ```

   The profile reads `training/data/arv-uniform.csv` and writes to
   `training/data/final-station-term/` unless overridden by `--arv` or
   `--out`. `--compare DIR` specifies the `evaluation/` directory of the
   no-ARV evaluation, `training/data/final-no-arv/evaluation` by default.

   The station-term model is evaluated only once on the earthquakes from 2020
   to 2024. To ensure that the comparison is possible, the command validates
   the no-ARV evaluation and loads its predictions before training begins. It
   exits with an error at that point if the no-ARV evaluation:

   - is incomplete or unreadable,
   - was generated from a different dataset or ARV table,
   - was generated with a profile or hurdle values that differ from the
     current `PROFILES[NO_ARV]`, or
   - has predictions for different rows.

   Specifying `--compare` for a profile that does not support comparison
   results in an error.

`results.json` and `results.md` contain the same metrics as those for the
other profiles, with two additions. The `station_term` object in `results.json`
describes the data behind the station terms:

| Field | Description |
| --- | --- |
| `rows` | Number of training rows passed to `station_term.fit`, including any it skips |
| `quakes` | Number of distinct earthquakes in those rows |
| `first_year`, `last_year` | Earliest and latest years represented in those rows |
| `stations` | Number of stations whose terms have a positive weight |
| `validation_quakes` | Number of earthquakes excluded for early stopping |
| `excluded` | Description of the excluded rows |

The `comparison` object in `results.json` and the "Compared with no-arv" and
"Regions" sections in `results.md` compare the two models earthquake by
earthquake at offset 0. Each model uses its own profile's hurdle values, and
the results are reported by station group and by epicentral region. Each
difference is the station-term model's value minus the no-ARV model's, so a
negative difference in felt RMSE or a positive difference in ETS favors the
station-term model:

- Felt RMSE and ETS are reported for both models, along with the difference
  for each metric and its 95% bootstrap interval, estimated by resampling
  whole earthquakes 3,000 times.
- `wins`, `losses`, and `ties` count the earthquakes with felt observations
  for which the station-term model has a smaller, larger, or equal sum of
  squared errors, respectively.
- `top_quake` is the ID of the earthquake for which the station-term model
  achieves the largest reduction in the sum of squared errors. If no
  earthquake shows a reduction, it identifies the earthquake with the
  smallest increase. `difference_without_top` is the difference in felt RMSE
  with that earthquake excluded.

An undefined value, such as the felt RMSE of a region with no felt rows, is
`null` in the JSON and `-` in the tables.

After the evaluation, build, pack, and check the model as in steps 7 to 9,
with `--profile station-term` for `build` and `check`. Like `evaluate`, they
read `training/data/arv-uniform.csv` and use
`training/data/final-station-term/` unless overridden by `--arv` or `--out`.
Pass the table of station terms written by `build` to `pack` using
`--station-terms`. The option must come immediately after `pack`:

```sh
training/.venv/bin/python -m training.final build --profile station-term --dataset training/data/dataset.npz
cargo run --release -p shindo-est-cli -- pack --station-terms training/data/final-station-term/model/station_terms.csv training/data/final-station-term/model/manifest.txt training/data/final-station-term/model/classifier.txt training/data/final-station-term/model/regressor.txt data/slab2/kur.csv data/slab2/izu.csv training/data/final-station-term/model/model.bin
cargo run --release -p shindo-est-cli -- info training/data/final-station-term/model/model.bin
training/.venv/bin/python -m training.final check --profile station-term --model training/data/final-station-term/model/model.bin --dataset training/data/dataset.npz
```

`build` (about 8 min, 2.6 GB of memory) computes the station terms twice. The
first time, it excludes the earthquakes used for early stopping. The second
time, it passes all training rows to `station_term.fit`. It saves the second
set of terms to `station-term.npz`, and writes `station_terms.csv`, the table
to distribute, with only the stations whose terms have a positive weight.

`check` (about 4 min, 1.8 GB of memory) first compares the station terms in
the model file with the terms in `station-term.npz` that were computed from
all five folds. It stops if they differ at any station in the dataset.
Otherwise, it uses the terms from the model file for the packed model and
those from `station-term.npz` for the LightGBM models. In `check.json`,
`station_term_splits` replaces `arv_splits` and counts the splits on column 10
in each model, and `station_terms` is the number of stations in the dataset
whose term in the model file is not zero.

## Replaying a quake

`training.replay` writes a quake file for the web page (`web/`), which
compares the predicted intensities with those observed in a particular quake.
It reads the hypocenter and the intensity class of each station that recorded
an intensity of 1 or higher from the JMA Seismic Intensity Database
(https://www.data.jma.go.jp/eqdb/data/shindo/), which provides intensity
classes but not instrumental intensities, and lists the stations in
`code_p.zip` that were in operation at the origin time. It needs `code_p.zip`
from step 1 above, read from `training/data/jma/` or the directory given with
`--jma`. The quake file goes to `training/data/replay/<ID>.json`, or under
the directory given with `--out`.

Give the time of the quake in Japan Standard Time to the minute. If several
quakes occurred within that minute, the command lists them and stops; give
the ID of one with `--id` instead:

```sh
training/.venv/bin/python -m training.replay --time 2026-07-28T16:27
training/.venv/bin/python -m training.replay --id 20260728162715
```

Each run with `--time` searches the database once. The response for a quake
is saved along with its retrieval date in the `raw` directory under the
output directory and reused on later runs, so `--id` queries the database
only when no saved response is available for that quake. To retrieve the
quake again, delete the saved response.

The database is part of the JMA website and may be used under the same
Public Data License as the bulletin; the quake file identifies the database
as its source and includes the retrieval date. As with the other generated
files, keep the quake files and the saved responses out of the repository;
under the default `training/data/`, git ignores them.
