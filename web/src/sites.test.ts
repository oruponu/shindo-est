// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {readFileSync} from 'node:fs';
import {describe, expect, it} from 'vitest';

import {parseArvTable} from './arv';
import {Quake, parseQuake} from './quake';
import {quakeSites, scenarioSites, uniformArv} from './sites';
import {parseStationList} from './stations';

/** Returns the text of a fixture file. */
function fixture(name: string): string {
  return readFileSync(new URL(`../fixtures/${name}`, import.meta.url), 'utf8');
}

const STATIONS = parseStationList(fixture('code_p.dat'));
const ARV = parseArvTable(fixture('arv.csv'));
const QUAKE = parseQuake(fixture('quake-fixture.json'));

describe('scenarioSites', () => {
  it('takes the stations in operation that have an ARV', () => {
    const sites = scenarioSites(STATIONS, ARV);
    expect(sites.stations.map(station => station.number)).toEqual([
      '7654301',
      '7654302',
      '7654303',
      '7654304',
      '7654305',
      '7654308',
    ]);
    expect(sites.withoutArv).toBe(1);
    expect(sites.withoutPosition).toBe(0);
    expect(Array.from(sites.arv)).toEqual([1.2, 2.0, 1.5, 0.9, 1.1, 1.3]);
    expect(sites.latitude[0]).toBe(35 + 1 / 60);
    expect(sites.longitude[0]).toBe(140 + 1 / 60);
  });
});

describe('uniformArv', () => {
  it('gives every station an ARV of one', () => {
    const arv = uniformArv(STATIONS);
    expect([...arv.keys()]).toEqual(STATIONS.map(station => station.number));
    expect([...arv.values()]).toEqual(STATIONS.map(() => 1));
  });

  it('leaves out no station in operation', () => {
    const sites = scenarioSites(STATIONS, uniformArv(STATIONS));
    expect(sites.withoutArv).toBe(0);
    expect(sites.stations).toEqual(
      STATIONS.filter(station => station.inOperation),
    );
  });
});

describe('quakeSites', () => {
  it('skips and counts operating numbers missing from the station list', () => {
    const quake: Quake = {...QUAKE, operating: ['7654301', '7654399']};
    const sites = quakeSites(STATIONS, ARV, quake);
    expect(sites.stations.map(station => station.number)).toEqual(['7654301']);
    expect(sites.withoutPosition).toBe(1);
  });

  it('counts stations without an ARV', () => {
    const sites = quakeSites(STATIONS, ARV, QUAKE);
    expect(sites.withoutArv).toBe(1);
    expect(sites.stations.map(station => station.number)).not.toContain(
      '7654306',
    );
    expect(sites.stations).toHaveLength(6);
  });
});
