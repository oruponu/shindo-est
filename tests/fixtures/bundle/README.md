# Model file fixture

This directory contains a small model file in layout 1 and the text files used
to pack it. The classifier and the regressor take each site's ARV instead of its
station term as input. Like the
[layout 2 fixture](../station-term-bundle/README.md), this fixture helps detect
unintended changes to the model file layout or to model predictions. The text
files used to pack the model file are synthetic and were written by hand for
this repository. No real earthquake, station, or Slab2 data is used.

Files:

- `manifest.txt`: the manifest in its canonical form.
- `classifier.txt` and `regressor.txt`: LightGBM models in text format, with
  single-split trees on `log_hypo` and `slab_top` (the classifier) and on
  `mj`, `log_arv`, and `path_frac` (the regressor). The test's hypocenters
  and sites exercise both branches of every split. Since `path_frac` depends
  on the slab thickness and dip, reading a grid incorrectly can change
  the predictions.
- `kuril.csv`: a 5 x 5 grid of nodes spanning 35.00 to 35.20 N and 140.00 to
  140.20 E, with depth increasing eastward by 10 km per column, starting at
  50 km, and a slab thickness of 40 km. No point is given for the node at
  35.10 N 140.10 E, so that node has no value.
- `izu_bonin.csv`: a 4 x 4 grid of nodes spanning 34.80 to 34.95 N and 140.00
  to 140.15 E, with a constant depth of 30 km and a slab thickness of 40 km.
- `model.bin`: the model file packed from the five files above.
- `expected.csv`: reference values for `model.bin`, one row per site for each
  call the test makes, with the inputs, the features, and the prediction. Finite
  numbers are written in Rust's shortest round-trip form, so that every language
  binding can compare its results with them bit for bit. Unknown floating-point
  values are written as `NaN`, and two `NaN` values are treated as equal when
  comparing results. For each of `instrumental`, `probability`, and
  `regression`, the command-line tests expect `null` in the response if the
  value in `expected.csv` is `NaN`. A row without an instrumental intensity has
  an `intensity_class` of `-1`. For the site with an ARV of 0, `feature_log_arv`
  is `-inf`. The file has no `site_station_term` column. The tests use a station
  term of 0 for every site in the file. The core library tests, the C ABI tests
  (`crates/shindo-est-ffi/tests/expected.rs`), the command-line tests
  (`crates/shindo-est-cli/tests/expected.rs`), and the tests of the Python
  binding, the .NET binding
  (`bindings/dotnet/tests/ShindoEst.Tests/PredictTests.cs`), and the WebAssembly
  module compare their predictions with it. The C ABI and command-line tests
  read `expected.csv` using `tests/rust/expected_csv.rs`, and the .NET tests
  read it using `bindings/dotnet/tests/Shared/ExpectedCsv.cs`.

## Regenerating

From the repository root:

```sh
cargo run --release -p shindo-est-cli -- pack \
    tests/fixtures/bundle/manifest.txt \
    tests/fixtures/bundle/classifier.txt \
    tests/fixtures/bundle/regressor.txt \
    tests/fixtures/bundle/kuril.csv \
    tests/fixtures/bundle/izu_bonin.csv \
    tests/fixtures/bundle/model.bin
```

The same text files always give the same bytes. A test in
`crates/shindo-est/tests/model_bundle.rs` fails when the packed bytes differ
from `model.bin`. If the change is intentional, regenerate `model.bin` and
review the test expectations. A change that breaks compatibility with
existing readers also requires a new layout version (see
`docs/model-format.md`).

Another test in `crates/shindo-est/tests/model_bundle.rs` fails when the
library's features or predictions differ from the values in `expected.csv`.
If the change is intentional, regenerate `expected.csv` and review the
differences. This command regenerates `expected.csv` for both fixtures:

```sh
SHINDO_EST_WRITE_EXPECTED=1 cargo test -p shindo-est --test model_bundle \
    committed_expected_values_match
```
