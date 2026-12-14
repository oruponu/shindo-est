// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {readFileSync} from 'node:fs';
import {describe, expect, it} from 'vitest';

import {attenuation, rangeLimit, toMethodClasses} from './equation';
import {STATUS_INVALID_INPUT, STATUS_OK} from './intensity';
import type {Hypocenter} from './quake';

interface ExpectedRow {
  hypocenter: Hypocenter;
  siteLatitude: number;
  siteLongitude: number;
  arv: number;
  instrumental: number;
  intensityClass: number;
  withinRange: number;
}

/** The rows of fixtures/equation/expected.csv (see its README). */
const EXPECTED: ExpectedRow[] = readFileSync(
  new URL('../fixtures/equation/expected.csv', import.meta.url),
  'ascii',
)
  .trim()
  .split('\n')
  .slice(1)
  .map(line => {
    const values = line.split(',').map(Number);
    if (values.length !== 10 || !values.every(Number.isFinite)) {
      throw new Error(`bad fixture row: ${line}`);
    }
    return {
      hypocenter: {
        latitude: values[0],
        longitude: values[1],
        depth: values[2],
        magnitude: values[3],
      },
      siteLatitude: values[4],
      siteLongitude: values[5],
      arv: values[6],
      instrumental: values[7],
      intensityClass: values[8],
      withinRange: values[9],
    };
  });

/** Returns the fixture's rows grouped by hypocenter, in file order. */
function groups(): ExpectedRow[][] {
  const byKey = new Map<string, ExpectedRow[]>();
  for (const row of EXPECTED) {
    const {latitude, longitude, depth, magnitude} = row.hypocenter;
    const key = [latitude, longitude, depth, magnitude].join(',');
    const group = byKey.get(key) ?? [];
    group.push(row);
    byKey.set(key, group);
  }
  return [...byKey.values()];
}

/** Returns the fixture's stations, the same for every hypocenter. */
function fixtureSites() {
  const rows = groups()[0];
  return {
    latitude: Float64Array.from(rows, row => row.siteLatitude),
    longitude: Float64Array.from(rows, row => row.siteLongitude),
    arv: Float64Array.from(rows, row => row.arv),
  };
}

const DEEPEST: Hypocenter = {
  latitude: 33,
  longitude: 137,
  depth: 150,
  magnitude: 7,
};

describe('attenuation', () => {
  it('reads seven hypocenters from the fixture', () => {
    expect(groups().map(group => group.length)).toEqual(
      Array.from<number>({length: 7}).fill(88),
    );
  });

  it('matches the reference implementation on every fixture row', () => {
    for (const rows of groups()) {
      const result = attenuation(rows[0].hypocenter, {
        latitude: Float64Array.from(rows, row => row.siteLatitude),
        longitude: Float64Array.from(rows, row => row.siteLongitude),
        arv: Float64Array.from(rows, row => row.arv),
      });
      rows.forEach((row, i) => {
        const where = `${JSON.stringify(row.hypocenter)} site ${i}`;
        expect(result.intensityClass[i], where).toBe(row.intensityClass);
        expect(result.withinRange[i], where).toBe(row.withinRange);
        expect(
          Math.abs(result.instrumental[i] - row.instrumental),
          where,
        ).toBeLessThanOrEqual(1e-9);
      });
    }
  });

  it('computes at 150 km but not deeper', () => {
    const sites = fixtureSites();
    const at = attenuation(DEEPEST, sites);
    expect(at.intensityClass.every(value => value >= 0)).toBe(true);
    const below = attenuation({...DEEPEST, depth: 150.0001}, sites);
    expect([...below.intensityClass]).toEqual(
      Array.from<number>({length: 88}).fill(-1),
    );
    expect(below.instrumental.every(Number.isNaN)).toBe(true);
    expect([...below.withinRange]).toEqual(
      Array.from<number>({length: 88}).fill(0),
    );
  });

  it('computes nothing for a magnitude of 0 or NaN', () => {
    const sites = fixtureSites();
    for (const magnitude of [0, -1, NaN, Infinity]) {
      const result = attenuation({...DEEPEST, magnitude}, sites);
      expect([...result.intensityClass], String(magnitude)).toEqual(
        Array.from<number>({length: 88}).fill(-1),
      );
    }
  });

  it('computes nothing for a negative or unknown depth', () => {
    const sites = fixtureSites();
    for (const depth of [-1, NaN]) {
      const result = attenuation({...DEEPEST, depth}, sites);
      expect([...result.intensityClass], String(depth)).toEqual(
        Array.from<number>({length: 88}).fill(-1),
      );
    }
  });

  it('skips only the sites whose input is invalid', () => {
    const result = attenuation(DEEPEST, {
      latitude: Float64Array.of(34, NaN, 34, 34),
      longitude: Float64Array.of(137, 137, 137, 137),
      arv: Float64Array.of(1, 1, 0, 1),
    });
    expect([...result.intensityClass].map(value => value >= 0)).toEqual([
      true,
      false,
      false,
      true,
    ]);
  });

  it('throws when the site arrays differ in length', () => {
    expect(() => {
      attenuation(DEEPEST, {
        latitude: Float64Array.of(34, 35),
        longitude: Float64Array.of(137),
        arv: Float64Array.of(1, 1),
      });
    }).toThrow(RangeError);
  });
});

describe('rangeLimit', () => {
  it('gives the distance limit of each Mw tier', () => {
    expect(rangeLimit(7.171, 50)).toBe(300);
    expect(rangeLimit(6.771, 50)).toBe(200);
    expect(rangeLimit(6.471, 50)).toBe(150);
    expect(rangeLimit(5.971, 50)).toBe(100);
  });

  it('gives 0 outside the magnitudes and depths of the data', () => {
    expect(rangeLimit(5.9, 50)).toBe(0);
    expect(rangeLimit(7.1, 121)).toBe(0);
    expect(rangeLimit(7.1, 5.9)).toBe(0);
    expect(rangeLimit(8.5, 50)).toBe(0);
  });
});

describe('toMethodClasses', () => {
  it('marks the sites without a class as invalid input', () => {
    const classes = toMethodClasses({
      intensityClass: Int32Array.of(3, -1, 0),
      instrumental: Float64Array.of(3.2, NaN, 0.1),
      withinRange: Uint8Array.of(1, 0, 0),
    });
    expect([...classes.intensityClass]).toEqual([3, -1, 0]);
    expect([...classes.status]).toEqual([
      STATUS_OK,
      STATUS_INVALID_INPUT,
      STATUS_OK,
    ]);
  });
});
