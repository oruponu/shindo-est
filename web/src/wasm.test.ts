// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {readFileSync} from 'node:fs';
import {beforeAll, describe, expect, it} from 'vitest';

import {modelUsesArv} from './manifest';
import {Model, initSync, intensityLabel} from './wasm/shindo_est';

const BUNDLE = new URL('../../tests/fixtures/bundle/', import.meta.url);
// The columns that hold the inputs of a call, the same for each of its sites.
const CALL_COLUMNS = [
  'hypocenter_latitude',
  'hypocenter_longitude',
  'hypocenter_depth',
  'hypocenter_magnitude',
  'offset',
];
const RESULT_ARRAYS = [
  'status',
  'intensityClass',
  'instrumental',
  'probability',
  'regression',
] as const;

/** One call to the fixture model and what the core returned for it. */
interface Call {
  latitude: number;
  longitude: number;
  depth: number;
  magnitude: number;
  offset: number;
  siteLatitude: number[];
  siteLongitude: number[];
  siteArv: number[];
  status: number[];
  intensityClass: number[];
  instrumental: number[];
  probability: number[];
  regression: number[];
}

/**
 * Returns the calls in expected.csv, in the order of the file. Consecutive
 * rows whose first five columns have the same text belong to one call; the
 * text is compared so that rows with a NaN depth still group.
 */
function readCalls(): Call[] {
  const lines = readFileSync(new URL('expected.csv', BUNDLE), 'utf8')
    .split('\n')
    .map(line => line.replace(/\r$/, ''))
    .filter(line => line !== '');
  const header = lines[0].split(',');
  const rows = lines.slice(1).map(line => {
    const cells = line.split(',');
    return new Map(header.map((name, index) => [name, cells[index]]));
  });
  const groups: Array<Array<Map<string, string>>> = [];
  let lastKey = '';
  for (const row of rows) {
    const key = CALL_COLUMNS.map(column => row.get(column)).join(',');
    if (groups.length === 0 || key !== lastKey) {
      groups.push([]);
      lastKey = key;
    }
    groups[groups.length - 1].push(row);
  }
  return groups.map((group): Call => {
    const numbers = (column: string) =>
      group.map(row => cellNumber(row.get(column)));
    const [latitude, longitude, depth, magnitude, offset] = CALL_COLUMNS.map(
      column => cellNumber(group[0].get(column)),
    );
    return {
      latitude,
      longitude,
      depth,
      magnitude,
      offset,
      siteLatitude: numbers('site_latitude'),
      siteLongitude: numbers('site_longitude'),
      siteArv: numbers('site_arv'),
      status: numbers('status'),
      intensityClass: numbers('intensity_class'),
      instrumental: numbers('instrumental'),
      probability: numbers('probability'),
      regression: numbers('regression'),
    };
  });
}

/**
 * Returns the number in a cell of expected.csv, or throws an Error if the
 * cell is missing or is not a number. A cell that reads NaN gives NaN.
 */
function cellNumber(text: string | undefined): number {
  if (text === undefined || text === '') {
    throw new Error('a cell of expected.csv is missing');
  }
  const value = Number(text);
  if (Number.isNaN(value) && text !== 'NaN') {
    throw new Error(`a cell of expected.csv is not a number: ${text}`);
  }
  return value;
}

describe('the WebAssembly module', () => {
  let model: Model;

  beforeAll(() => {
    initSync({
      module: readFileSync(
        new URL('./wasm/shindo_est_bg.wasm', import.meta.url),
      ),
    });
    model = Model.fromBytes(readFileSync(new URL('model.bin', BUNDLE)));
  });

  it('predictions match expected.csv', () => {
    const calls = readCalls();
    expect(calls.length).toBeGreaterThan(1);
    for (const [index, call] of calls.entries()) {
      const prediction = model.predict(
        call.latitude,
        call.longitude,
        call.depth,
        call.magnitude,
        Float64Array.from(call.siteLatitude),
        Float64Array.from(call.siteLongitude),
        Float64Array.from(call.siteArv),
        call.offset,
      );
      // toEqual compares numbers by Object.is, so NaN matches NaN and 0 does
      // not match -0.
      try {
        for (const name of RESULT_ARRAYS) {
          expect(
            Array.from(prediction[name]),
            `call ${index + 1}, ${name}`,
          ).toEqual(call[name]);
        }
      } finally {
        prediction.free();
      }
    }
  });

  it('the fixture model asks for an ARV table', () => {
    // Its arv_source starts with "None", which is not the lower-case none
    // that marks models trained without the ARV.
    expect(modelUsesArv(model.manifest)).toBe(true);
  });

  it('fromBytes rejects a file that is not a model', () => {
    const bytes = readFileSync(new URL('../fixtures/arv.csv', import.meta.url));
    // The message tells this error from a trap, which is also an Error.
    expect(() => {
      Model.fromBytes(bytes);
    }).toThrow('the bytes are not a model file');
  });

  it('predict rejects arrays of different lengths', () => {
    const predictOneSite = (siteLongitude: number[], siteArv: number[]) => {
      model.predict(
        /* latitude= */ 35,
        /* longitude= */ 140,
        /* depth= */ 10,
        /* magnitude= */ 6,
        /* siteLatitude= */ Float64Array.of(35),
        Float64Array.from(siteLongitude),
        Float64Array.from(siteArv),
        /* offset= */ 0,
      );
    };
    expect(() => {
      predictOneSite([140, 141], [1]);
    }).toThrow('differ in length');
    expect(() => {
      predictOneSite([140], [1, 2]);
    }).toThrow('differ in length');
  });

  it('intensityLabel names only integer classes', () => {
    const labels = ['0', '1', '2', '3', '4', '5-', '5+', '6-', '6+', '7'];
    for (const [value, label] of labels.entries()) {
      expect(intensityLabel(value)).toBe(label);
    }
    for (const value of [NaN, Infinity, 5.5, 10, 2 ** 32, -0.5]) {
      expect(intensityLabel(value)).toBeUndefined();
    }
  });
});
