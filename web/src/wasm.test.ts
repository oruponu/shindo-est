// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {readFileSync} from 'node:fs';
import {beforeAll, describe, expect, it} from 'vitest';

import {modelUsesArv} from './manifest';
import {Model, initSync, intensityLabel} from './wasm/shindo_est';

// A model that takes the ARV.
const BUNDLE = new URL('../../tests/fixtures/bundle/', import.meta.url);
// A model that takes the station term, with a table of station terms.
const STATION_TERM_BUNDLE = new URL(
  '../../tests/fixtures/station-term-bundle/',
  import.meta.url,
);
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
  siteStationTerm: number[];
  status: number[];
  intensityClass: number[];
  instrumental: number[];
  probability: number[];
  regression: number[];
}

/**
 * Returns the calls in the expected.csv of a bundle, in the order of the
 * file. Consecutive rows whose first five columns have the same text belong
 * to one call; the text is compared so that rows with a NaN depth still
 * group. A file without the site_station_term column gives 0 at every site.
 */
function readCalls(bundle: URL): Call[] {
  const lines = readFileSync(new URL('expected.csv', bundle), 'utf8')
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
      siteStationTerm: header.includes('site_station_term')
        ? numbers('site_station_term')
        : group.map(() => 0),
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
  let stationTermModel: Model;

  beforeAll(() => {
    initSync({
      module: readFileSync(
        new URL('./wasm/shindo_est_bg.wasm', import.meta.url),
      ),
    });
    model = Model.fromBytes(readFileSync(new URL('model.bin', BUNDLE)));
    stationTermModel = Model.fromBytes(
      readFileSync(new URL('model.bin', STATION_TERM_BUNDLE)),
    );
  });

  // The models are opened in beforeAll, after the cases are listed.
  it.each([
    ['the ARV', BUNDLE, () => model],
    ['the station term', STATION_TERM_BUNDLE, () => stationTermModel],
  ])(
    'predictions of the model that takes %s match expected.csv',
    (_, bundle, fixtureModel) => {
      const fixture = fixtureModel();
      const calls = readCalls(bundle);
      expect(calls.length).toBeGreaterThan(1);
      for (const [index, call] of calls.entries()) {
        const prediction = fixture.predict(
          call.latitude,
          call.longitude,
          call.depth,
          call.magnitude,
          Float64Array.from(call.siteLatitude),
          Float64Array.from(call.siteLongitude),
          Float64Array.from(call.siteArv),
          Float64Array.from(call.siteStationTerm),
          call.offset,
        );
        // toEqual compares numbers by Object.is, so NaN matches NaN and 0
        // does not match -0.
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
    },
  );

  it('the fixture model asks for an ARV table', () => {
    // Its arv_source starts with "None", which is not the lower-case none
    // that marks models trained without the ARV.
    expect(modelUsesArv(model)).toBe(true);
  });

  it('the station term fixture model does not ask for an ARV table', () => {
    expect(modelUsesArv(stationTermModel)).toBe(false);
  });

  it('usesStationTerm tells which site input the model takes', () => {
    expect(model.usesStationTerm).toBe(false);
    expect(stationTermModel.usesStationTerm).toBe(true);
  });

  it('stationTerm looks up the table by the exact number', () => {
    expect(stationTermModel.stationTerm('9990001')).toBe(0.4);
    expect(stationTermModel.stationTerm('9990002')).toBe(-0.3);
    // The leading zero is part of the number.
    expect(stationTermModel.stationTerm('0990003')).toBe(0.125);
    expect(stationTermModel.stationTerm('990003')).toBe(0);
    expect(stationTermModel.stationTerm('1234567')).toBe(0);
    expect(stationTermModel.stationTerm('')).toBe(0);
    expect(stationTermModel.stationTerm(' 9990001')).toBe(0);
  });

  it('stationTerm gives 0 for a model that takes the ARV', () => {
    expect(model.stationTerm('9990001')).toBe(0);
    expect(model.stationTerm('1234567')).toBe(0);
  });

  it('fromBytes rejects a file that is not a model', () => {
    const bytes = readFileSync(new URL('../fixtures/arv.csv', import.meta.url));
    // The message tells this error from a trap, which is also an Error.
    expect(() => {
      Model.fromBytes(bytes);
    }).toThrow('the bytes are not a model file');
  });

  it('predict rejects arrays of different lengths', () => {
    const predictOneSite = (
      siteLongitude: number[],
      siteArv: number[],
      siteStationTerm: number[],
    ) => {
      model.predict(
        /* latitude= */ 35,
        /* longitude= */ 140,
        /* depth= */ 10,
        /* magnitude= */ 6,
        /* siteLatitude= */ Float64Array.of(35),
        Float64Array.from(siteLongitude),
        Float64Array.from(siteArv),
        Float64Array.from(siteStationTerm),
        /* offset= */ 0,
      );
    };
    expect(() => {
      predictOneSite([140, 141], [1], [0]);
    }).toThrow('differ in length');
    expect(() => {
      predictOneSite([140], [1, 2], [0]);
    }).toThrow('differ in length');
    expect(() => {
      predictOneSite([140], [1], [0, 0]);
    }).toThrow('differ in length');
    expect(() => {
      predictOneSite([140], [1], []);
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
