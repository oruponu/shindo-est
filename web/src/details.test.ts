// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {Classes, MethodClasses} from './compare';
import {
  classText,
  matchesStationName,
  stationRow,
  stationRows,
} from './details';
import {STATUS_OK, STATUS_OUT_OF_SCOPE} from './intensity';
import type {Method, PredictedMethod} from './layout';
import {ja} from './locales/ja';
import {SiteSet} from './sites';
import {Station} from './stations';

function station(number: string, name = number): Station {
  return {number, name, latitude: 35, longitude: 140, inOperation: true};
}

function sites(stations: Station[]): SiteSet {
  return {
    stations,
    latitude: new Float64Array(stations.length).fill(35),
    longitude: new Float64Array(stations.length).fill(140),
    arv: new Float64Array(stations.length).fill(1),
    withoutArv: 0,
    withoutPosition: 0,
  };
}

/** Returns the classes of a method, each with an ok status. */
function classes(values: number[]): MethodClasses {
  return {
    status: new Int32Array(values.length).fill(STATUS_OK),
    intensityClass: Int32Array.from(values),
  };
}

function withModel(
  model: MethodClasses,
  equation: MethodClasses | null = null,
): Classes {
  const methods = new Map<PredictedMethod, MethodClasses>([['model:a', model]]);
  if (equation !== null) {
    methods.set('equation', equation);
  }
  return methods;
}

const THREE: readonly Method[] = ['observed', 'model:a', 'equation'];
const NO_OBSERVATIONS: ReadonlyMap<string, number> = new Map();

describe('stationRows', () => {
  it('lists the highest observed classes first, then the highest predicted', () => {
    const rows = stationRows(
      sites([station('a'), station('b'), station('c'), station('d')]),
      THREE,
      withModel(classes([3, 5, 4, 6]), classes([2, 4, 4, 5])),
      new Map([
        ['a', 5],
        ['b', 5],
        ['c', 6],
      ]),
    );
    expect(rows.map(row => row.number)).toEqual(['c', 'b', 'a', 'd']);
    expect(rows[0]).toEqual({
      number: 'c',
      name: 'c',
      classes: new Map<Method, number>([
        ['observed', 6],
        ['model:a', 4],
        ['equation', 4],
      ]),
    });
    expect(rows[3].classes.get('observed')).toBe(-1);
  });

  it('orders by prediction when nothing is observed', () => {
    const rows = stationRows(
      sites([station('a'), station('b'), station('c')]),
      ['model:a', 'equation'],
      withModel(classes([2, 4, 4]), classes([1, 1, 3])),
      new Map([['a', 9]]),
    );
    expect(rows.map(row => row.number)).toEqual(['c', 'b', 'a']);
    expect(rows[0].classes.has('observed')).toBe(false);
  });

  it('follows the order of the maps in its columns and its sorting', () => {
    const rows = stationRows(
      sites([station('a'), station('b'), station('c'), station('d')]),
      ['equation', 'model:b', 'observed', 'model:a'],
      new Map<PredictedMethod, MethodClasses>([
        ['model:a', classes([9, 1, 1, 1])],
        ['model:b', classes([1, 3, 2, 2])],
        ['equation', classes([4, 5, 5, 5])],
      ]),
      new Map([['d', 1]]),
    );
    expect(rows.map(row => row.number)).toEqual(['d', 'b', 'c', 'a']);
    expect([...rows[0].classes]).toEqual([
      ['equation', 5],
      ['model:b', 2],
      ['observed', 1],
      ['model:a', 1],
    ]);
  });

  it('orders stations of the same classes by number', () => {
    const rows = stationRows(
      sites([station('b'), station('a')]),
      ['model:a'],
      withModel(classes([2, 2])),
      NO_OBSERVATIONS,
    );
    expect(rows.map(row => row.number)).toEqual(['a', 'b']);
  });

  it('leaves out stations where every class is below 1', () => {
    const rows = stationRows(
      sites([station('a'), station('b')]),
      THREE,
      withModel(classes([0, 1]), classes([0, -1])),
      new Map([['a', 0]]),
    );
    expect(rows.map(row => row.number)).toEqual(['b']);
  });

  it('takes no class from a method without a map', () => {
    const rows = stationRows(
      sites([station('a'), station('b')]),
      ['model:a'],
      withModel(classes([2, 0]), classes([0, 5])),
      new Map([['b', 4]]),
    );
    expect(rows.map(row => row.number)).toEqual(['a']);
    expect([...rows[0].classes.keys()]).toEqual(['model:a']);
  });

  it('has no equation column where the equation is not computed', () => {
    const rows = stationRows(
      sites([station('a')]),
      ['model:a'],
      withModel(classes([2])),
      NO_OBSERVATIONS,
    );
    expect(rows[0].classes.has('equation')).toBe(false);
  });

  it('gives no class where a method did not run', () => {
    const model = classes([3]);
    model.status[0] = STATUS_OUT_OF_SCOPE;
    const rows = stationRows(
      sites([station('a')]),
      THREE,
      withModel(model, classes([-1])),
      new Map([['a', 2]]),
    );
    expect([...rows[0].classes]).toEqual([
      ['observed', 2],
      ['model:a', -1],
      ['equation', -1],
    ]);
  });
});

describe('stationRow', () => {
  it('reads a station that was observed but not predicted', () => {
    const row = stationRow(
      station('z'),
      sites([station('a')]),
      ['observed', 'model:a'],
      withModel(classes([3])),
      new Map([['z', 4]]),
    );
    expect(row).toEqual({
      number: 'z',
      name: 'z',
      classes: new Map<Method, number>([
        ['observed', 4],
        ['model:a', -1],
      ]),
    });
  });

  it('drops the mark after the name of a station run by others', () => {
    const row = stationRow(
      station('a', 'Town\uff0a'),
      sites([station('a')]),
      ['model:a'],
      withModel(classes([3])),
      NO_OBSERVATIONS,
    );
    expect(row.name).toBe('Town');
  });
});

describe('classText', () => {
  it('writes a dash for a missing class', () => {
    expect(classText(-1, ja)).toBe('—');
  });

  it('writes the label of a class', () => {
    expect(classText(6, ja)).toBe(ja.classLabels[6]);
  });
});

describe('matchesStationName', () => {
  it('matches a part of the name, ignoring case', () => {
    expect(matchesStationName('Uki Toyono', 'TOYO')).toBe(true);
    expect(matchesStationName('Uki Toyono', 'yatsu')).toBe(false);
  });

  it('needs every word of the query', () => {
    expect(matchesStationName('Uki Toyono', 'toyo uki')).toBe(true);
    expect(matchesStationName('Uki Toyono', 'uki yatsu')).toBe(false);
  });

  it('matches every name with an empty query', () => {
    expect(matchesStationName('Uki Toyono', '  ')).toBe(true);
  });

  it('matches half-width kana to full-width kana', () => {
    // Full-width and half-width katakana for "uki".
    expect(matchesStationName('\u30a6\u30ad', '\uff73\uff77')).toBe(true);
  });
});
