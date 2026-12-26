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
  `training.replay`, with observations at four stations and one unmatched
  observation.
- `equation/expected.csv`: the expected values of the attenuation relation
  (`src/equation.ts`) at the coordinates of 88 real stations, computed by
  a Python reference implementation; see the
  [notes on its source and inputs](equation/README.md).
- `release-digests.json`: digests of the released model and its predictions;
  see [Release digests](#release-digests).

## Release digests

`release-digests.json` contains the SHA-256 digest of the released model
(`public/data/model.bin`). For each quake served with the page, it also
contains the number of sites and the SHA-256 digest of the model's
predictions at offset 0. The prediction digest is computed over the raw bytes
of the `status`, `intensityClass`, `instrumental`, `probability`, and
`regression` arrays, in that order.

`src/release.test.ts` runs the released model again and compares the results
with the values stored in `release-digests.json`.

Regenerate the file only when the released model or data changes. From
`web/`, run these commands in order:

```sh
npm run wasm
npm run fetch-release
SHINDO_EST_WRITE_DIGESTS=1 npx vitest run src/release.test.ts
```

Do not regenerate the file to accommodate a change to the library. If a
library change alone causes a mismatch, the library's predictions have
changed.
