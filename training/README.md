# Training

The `training` package builds training data from public sources and compares
three ARV cases: the ARV derived from the Cabinet Office's seismic intensity
increments (`cabinet_office`), the ARV provided by J-SHIS (`jshis`), and no
ARV (`none`, as a baseline). It then compares variants of the training
settings, evaluates the selected settings once, and trains the model that
`shindo-est pack` turns into a model file.
[docs/model-card.md](../docs/model-card.md) describes that model.

For each split, all three cases use the same rows: earthquakes from 2004 to
2019 at stations with an ARV from both sources. About 20% of the stations
are held out from training, allowing separate evaluation on training and
held-out stations. The dataset also includes earthquakes from 2020 to 2024,
which are excluded from the comparison and reserved for a final evaluation.

The later stages use only the Cabinet Office's ARV and include all stations
for which it is available. They exclude the suspicious unfelt rows of
earthquakes shallower than 150 km: an unfelt row is suspicious when another
station within 20 km recorded an instrumental intensity of 2.5 or more,
which suggests that the unfelt station may have been out of operation.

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

- Do not commit or redistribute the source files. The terms of both ARV
  sources forbid distributing copies of the data, including copies converted
  to another format.
- Do not distribute `arv.csv` or `dataset.npz`. They hold values taken from
  the sources for each station.
- The models, including those packed in a model file, are trained on the
  dataset, and those using ARV may contain split thresholds derived from
  ARV values. The predictions are probabilities and intensities computed by
  the models, and `results.md` and `results.json` hold aggregate measures.
  Both ARV sources allow distributing processed products under their
  respective terms, including attribution requirements.
  `dataset-summary.json` holds counts taken only from the JMA files, some of
  them for each station. Check that these files comply with the terms before
  publishing them.

| Source | Files | Place |
|---|---|---|
| JMA seismic intensity bulletin and station list | `i2004.zip` to `i2024.zip`, `code_p.zip` | `training/data/jma/` |
| Cabinet Office, nationwide seismic intensity increments on a 250 m mesh | `to250mr3japan.zip` | `training/data/ground/` |
| J-SHIS (NIED), surface ground model, Vs 400 m/s to the surface | `Z-V4-JAPAN-AMP-VS400_M250.zip` | `training/data/ground/` |

- **JMA**: `training.sources` fetches the files listed on
  https://www.data.jma.go.jp/eqev/data/bulletin/shindo_e.html . They may be
  used under the Public Data License (Version 1.0), citing the source as
  "Source: Japan Meteorological Agency website (URL of the page)" and,
  when the content is edited, stating so
  (https://www.jma.go.jp/jma/en/copyright.html).
- **Cabinet Office**: download `to250mr3japan.zip` from the dataset
  https://www.geospatial.jp/ckan/dataset/1312 on G-Spatial Information
  Center, which requires logging in. The data come from the Cabinet Office's
  study group on the model of earthquakes directly beneath the Tokyo
  metropolitan area. Its terms of use (published on the same page) require
  citing that study group, allow distributing products edited from the data,
  and forbid distributing copies of the data.
- **J-SHIS**: download
  https://www.j-shis.bosai.go.jp/map/JSHIS2/data/Z/V4/JAPAN/AMP/Z-V4-JAPAN-AMP-VS400_M250.zip .
  The terms (https://www.j-shis.bosai.go.jp/agreement) allow distributing
  edited products and forbid distributing copies of the data. Work that
  quotes the surface ground data cites the references in the rules for the
  surface ground data files on the J-SHIS download page, such as
  Wakamatsu, K. and Matsuoka, M. (2013): Nationwide 7.5-Arc-Second Japan
  Engineering Geomorphologic Classification Map and Vs30 Zoning, Journal of
  Disaster Research, Vol. 8, No. 5, pp. 904-911.

Keep the downloaded files unchanged; the ZIP files are read without
extracting them.

## Checking the sources

[`SHA256SUMS`](SHA256SUMS) records the SHA-256 of every source file.
`training.sources fetch`, `training.arv`, and `training.dataset` check the
source files they read against it and stop when one differs, so that a
replaced source does not silently change the data. To check files by hand:

```sh
training/.venv/bin/python -m training.sources verify training/data/ground/to250mr3japan.zip training/data/ground/Z-V4-JAPAN-AMP-VS400_M250.zip
```

When a check fails:

- If the file was downloaded by hand, download it again; the copy may be
  broken.
- A JMA file whose download differs is left as `<name>.part`. If JMA has
  replaced the file, the data built from it may change. To accept the new
  file, delete the old file, the `.part` file, and the line in `SHA256SUMS`,
  then run `training.sources fetch --record <name>`, which downloads the file
  and records it.
- To accept a new ground data file, delete its line in `SHA256SUMS` and run
  `training.sources record <path>`.

Commit the changed `SHA256SUMS`, since the results depend on it.

## Steps

1. Fetch the JMA files into `training/data/jma/` (about 30 s, 39 MB). Files
   already there are checked, not downloaded again.

   ```sh
   training/.venv/bin/python -m training.sources fetch
   ```

2. Look up each station's ARV in both ground data files and write
   `training/data/arv.csv` (about 3 s). Stations outside the first-order
   meshes, or in a mesh without data, get no ARV from that source.

   ```sh
   training/.venv/bin/python -m training.arv
   ```

3. Build the training data, `training/data/dataset.npz`, and its summary,
   `training/data/dataset-summary.json` (about 4 s, 0.8 GB of memory).

   ```sh
   training/.venv/bin/python -m training.dataset --jma training/data/jma --out training/data/dataset.npz
   ```

4. Train each ARV case on each split (about 90 min for the 21 trainings,
   2.4 GB of memory, 2.6 GB on disk). The `year` split trains on the
   earthquakes from 2004 to 2016 and tests on those from 2017 to 2019. Each
   `region:<name>` split groups the earthquakes from 2004 to 2019 into six
   regions by epicenter, and tests on one region after training on the
   others, so no earthquake appears in both the training and test sets.

   ```sh
   training/.venv/bin/python -m training.compare_arv run --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/compare-arv
   ```

   `--case` and `--split` train only some of them:

   ```sh
   training/.venv/bin/python -m training.compare_arv run --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/compare-arv --case cabinet_office --split year
   ```

   A stopped run picks up where it left off: a case and split is skipped
   when its files are there and were made from the same inputs and commit.
   If the working tree has changes, including untracked files, nothing is
   skipped: every selected case and split is trained again. Commit or remove
   the changes before running.

5. Evaluate the trained models and write `results.md` and `results.json` in
   the same directory (about 5 s). Pass the same `--dataset` and `--arv`; the
   report stops if the predictions were made from other files.

   ```sh
   training/.venv/bin/python -m training.compare_arv report --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/compare-arv
   ```

6. Train a model for each variant of the training settings on the `year`
   split. Without `--variant`, `run` trains the five default variants in turn:
   `baseline`, `guard` (the classifier's leaf outputs capped), `guard-long`
   (up to 10,000 trees), `guard-weighted` (the regressor's rows weighted by
   their intensity class), and `guard-long-weighted`. Each took 3 to 6 min
   and used 1.9 GB of memory, about 23 min in total. A stopped run resumes
   as in step 4.

   ```sh
   training/.venv/bin/python -m training.tuning run --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/tuning
   ```

   Use `--variant` to train only the named variants, which can include the
   other variants defined in `VARIANTS` in `training/tuning.py`:

   ```sh
   training/.venv/bin/python -m training.tuning run --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/tuning --variant guard
   ```

7. Evaluate the variants, select a hurdle threshold and a logit slope per
   unit of intensity (`logit_per_intensity`) for each, and write `results.md`
   and `results.json` in the same directory (about 2 s). The settings chosen
   from these results, with their hurdle values, are the constants
   `SETTINGS` and `HURDLE` in `training/final.py`.

   ```sh
   training/.venv/bin/python -m training.tuning report --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/tuning
   ```

8. Evaluate the selected settings once on the earthquakes from 2020 to 2024,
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

9. Train the final model, the one to distribute, on all eligible rows from
   2004 to 2024, including those at held-out stations (about 8 min, 2.6 GB
   of memory). Early stopping on 10% of the earthquakes, with a cap of 3,000
   rounds, determines the number of trees. The models are then retrained on
   all eligible rows with 10% more trees. `build` needs a clean working tree
   and a finished evaluation from the same inputs, except for the commit.
   It writes `classifier.txt`, `regressor.txt`, `manifest.txt`, and
   `build.json` in `training/data/final/model/` and prints `build.json`.

   ```sh
   training/.venv/bin/python -m training.final build --dataset training/data/dataset.npz --arv training/data/arv.csv --out training/data/final
   ```

10. Pack the model file and print its manifest (a few seconds):

    ```sh
    cargo run --release -p shindo-est-cli -- pack training/data/final/model/manifest.txt training/data/final/model/classifier.txt training/data/final/model/regressor.txt data/slab2/kur.csv data/slab2/izu.csv training/data/final/model/model.bin
    cargo run --release -p shindo-est-cli -- info training/data/final/model/model.bin
    ```

11. Check the model file against the LightGBM models on all candidate
    stations for the earthquakes from 2020 to 2024, about 4.9 million pairs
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
