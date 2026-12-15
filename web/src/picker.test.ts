// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {groupQuakes, matchesQuery, neighbor} from './picker';
import {Quake} from './quake';

/** Returns a quake of a year, named by its region. */
function quake(
  year: number,
  epicenterName = `Region-${year}`,
  epicenterNameEn: string | null = null,
): Quake {
  return {
    id: `${year}0101120000`,
    originTime: `${year}-01-01T12:00:00.0+09:00`,
    epicenterName,
    epicenterNameEn,
    hypocenter: {latitude: 35, longitude: 140, depth: 10, magnitude: 6},
    source: 'Test',
    operating: [],
    observations: new Map(),
    unmatchedStations: 0,
    unknownClasses: 0,
  };
}

const QUAKES = [quake(2011), quake(2025), quake(2026), quake(2024)];

describe('groupQuakes', () => {
  it('splits the quakes at the training period, newest first', () => {
    const groups = groupQuakes(QUAKES);
    expect(groups.after.map(item => item.id)).toEqual([
      '20260101120000',
      '20250101120000',
    ]);
    expect(groups.during.map(item => item.id)).toEqual([
      '20240101120000',
      '20110101120000',
    ]);
  });
});

describe('matchesQuery', () => {
  const kumamoto = quake(2016, 'Kumamoto-region');

  it('matches part of the epicenter name in any case', () => {
    expect(matchesQuery(kumamoto, 'kumamoto')).toBe(true);
    expect(matchesQuery(kumamoto, 'Tokachi')).toBe(false);
  });

  it('matches the year', () => {
    expect(matchesQuery(kumamoto, '2016')).toBe(true);
    expect(matchesQuery(kumamoto, '2018')).toBe(false);
  });

  it('matches part of the English name', () => {
    const named = quake(2016, 'Region-2016', 'Kumamoto Region');
    expect(matchesQuery(named, 'kumamoto reg')).toBe(true);
    expect(matchesQuery(named, 'Region-2016')).toBe(true);
  });

  it('matches every quake for an empty query', () => {
    expect(matchesQuery(kumamoto, '  ')).toBe(true);
  });
});

describe('neighbor', () => {
  it('moves from the last quake after the period to the first during it', () => {
    const next = neighbor(QUAKES, QUAKES[1], 1);
    expect(next?.id).toBe('20240101120000');
    expect(neighbor(QUAKES, QUAKES[3], -1)?.id).toBe('20250101120000');
  });

  it('stops at the ends', () => {
    expect(neighbor(QUAKES, QUAKES[2], -1)).toBeNull();
    expect(neighbor(QUAKES, QUAKES[0], 1)).toBeNull();
  });
});
