# Model file fixture with station terms

This directory contains a small model file in layout 2 and the text files used
to pack it, apart from the slab grids. The classifier and the regressor use each
site's station term in place of its ARV. Like the
[layout 1 fixture](../bundle/README.md), this fixture helps detect unintended
changes to the model file layout or to model predictions. The text files used to
pack the model file are synthetic and were written by hand for this repository.
The station numbers and the station terms are fictional, and no real earthquake,
station, or Slab2 data is used.

Files:

- `manifest.txt`: the manifest in its canonical form.
- `classifier.txt` and `regressor.txt`: LightGBM models in text format, with
  single-split trees on `log_hypo`, `slab_top`, and `station_term` (the
  classifier) and on `mj`, `station_term`, and `path_frac` (the regressor).
  The test's hypocenters and sites exercise both branches of every split.
  Both models split on `station_term` at 0.125 and -0.125. One site has a
  station term of exactly 0.125, so both models take the left branch of the
  split at 0.125 for that site. Another site has a station term below -0.125, so
  treating its negative station term as 0 would change its prediction. Because
  feature values are rounded to binary32 before the trees are evaluated, the
  thresholds were chosen to be exactly representable in binary32.
- `station_terms.csv`: the station terms of four stations. One number starts
  with 0, one has five digits, and one station term is negative zero; the
  model file preserves its sign.
- `model.bin`: the model file packed from the four files above and the grids
  `kuril.csv` and `izu_bonin.csv` in `../bundle`.
- `expected.csv`: reference values for `model.bin`, in the form of
  `expected.csv` in `../bundle`, with two differences: the column
  `site_station_term` follows `site_arv`, and `feature_station_term` takes the
  place of `feature_log_arv`. Two of the sites are invalid: one has an ARV of 0,
  and the other has a station term of NaN. The same tests used for the
  [layout 1 fixture](../bundle/README.md) compare their predictions with these
  reference values.

## Regenerating

From the repository root:

```sh
cargo run --release -p shindo-est-cli -- pack \
    --station-terms tests/fixtures/station-term-bundle/station_terms.csv \
    tests/fixtures/station-term-bundle/manifest.txt \
    tests/fixtures/station-term-bundle/classifier.txt \
    tests/fixtures/station-term-bundle/regressor.txt \
    tests/fixtures/bundle/kuril.csv \
    tests/fixtures/bundle/izu_bonin.csv \
    tests/fixtures/station-term-bundle/model.bin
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
