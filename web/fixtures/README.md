# Web page fixtures

Files containing fictional data for the tests and for trying the page without
real data. No real station, quake, or ARV data is used.

- `code_p.dat`: eight fictional stations in the station list format, within
  the fixture model's grid (`tests/fixtures/bundle/model.bin`). Station
  7654307 stopped operating in 2020.
- `arv.csv`: an ARV table in the format `training.arv` writes. Station
  7654306 has no Cabinet Office ARV.
- `quake-fixture.json`: a quake file in the format `training.replay` writes,
  with observations at four stations and one unmatched observation.
