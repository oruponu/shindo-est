# Web page fixtures

Files for the tests and for trying the page without real data. The files at
the top level contain fictional data; no real station, quake, or ARV data is
used in them.

- `code_p.dat`: eight fictional stations in the station list format, within
  the fixture model's grid (`tests/fixtures/bundle/model.bin`). Station
  7654307 stopped operating in 2020.
- `arv.csv`: an ARV table in the format `training.arv` writes. Station
  7654306 has no Cabinet Office ARV.
- `quake-fixture.json`: a quake file in the format `training.replay` writes,
  with observations at four stations and one unmatched observation.
- `equation/expected.csv`: the expected values of the attenuation relation
  (`src/equation.ts`) at the coordinates of 88 real stations, computed by
  a Python reference implementation; see the
  [notes on its source and inputs](equation/README.md).
