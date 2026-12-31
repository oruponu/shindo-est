# Web page fixtures

These files are used in the tests and let you try out the page without real
data. Except for `release-digests.json`, the top-level files contain only
fictional station, quake, and ARV data.

- `code_p.dat`: eight fictional stations in the station list format, within
  the fixture model's grid (`tests/fixtures/bundle/model.bin`). Station
  7654307 stopped operating in 2020.
- `arv.csv`: an ARV table in the format produced by `training.arv`. Station
  7654306 has no Cabinet Office ARV.
- `quake-fixture.json`: a quake file in the format produced by
  `training.replay`, with observations at four stations and
  `unmatched_stations` set to 1.
- `equation/expected.csv`: the expected values of the attenuation relation
  (`src/equation.ts`) at the coordinates of 88 real stations, computed by
  a Python reference implementation; see the
  [notes on its source and inputs](equation/README.md).
- `release-digests.json`: digests of the released models and their
  predictions; see [Release digests](#release-digests).

## Release digests

`release-digests.json` contains one entry for each model served with the page,
keyed by the model ID in `public/data/index.json`. Each entry contains the
SHA-256 digest of the model file. For each quake served with the page, it also
contains the number of prediction sites and the SHA-256 digest of the model's
predictions at offset 0. The sites are the stations in the station list that
were in operation at the time of the quake, each with an ARV of 1.0. The
prediction digest is computed over the raw bytes of the `status`,
`intensityClass`, `instrumental`, `probability`, and `regression` arrays, in
that order.

`src/release.test.ts` runs the released models and compares the results with
the values stored in `release-digests.json`. Without `public/data/index.json`,
the test fails in CI and when recording digests, and is skipped in any other
run.

For models that use station terms, the test supplies each site's station term.
For models that do not use station terms, the test runs twice, once with all
station terms set to 0 and once with all station terms set to 0.7. Both runs
must match the recorded results.

Record digests only when a released model, the station list, or the quake data
changes. From `web/`, run these commands in order:

```sh
npm run wasm
npm run fetch-release
SHINDO_EST_WRITE_DIGESTS=1 npx vitest run src/release.test.ts
```

The last command records a model's digests only if the model ID has no entry or
the SHA-256 digest of the model file differs from the recorded one. If the
station list or the quake data has changed, delete the entry for each unchanged
model from `release-digests.json` before running the last command.

Do not record digests again to accommodate a change to the library. If a
library change alone causes a mismatch, the library's predictions have
changed.
