// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {readFileSync} from 'node:fs';
import {describe, expect, it} from 'vitest';

import {parseStationList} from './stations';

const FIXTURE = readFileSync(
  new URL('../fixtures/code_p.dat', import.meta.url),
  'utf8',
);

describe('parseStationList', () => {
  it('converts degrees and minutes', () => {
    const [station] = parseStationList(
      '7654301\tTest\t3501\t14030\t199604011200\t\n',
    );
    expect(station.number).toBe('7654301');
    expect(station.name).toBe('Test');
    expect(station.latitude).toBe(35 + 1 / 60);
    expect(station.longitude).toBe(140 + 30 / 60);
  });

  it('marks only open periods as in operation', () => {
    const stations = parseStationList(
      '7654301\tOpen\t3501\t14001\t199604011200\t\n' +
        '7654302\tClosed\t3501\t14001\t199604011200\t202001011200\n' +
        '7654303\tUnknown\t3501\t14001\t999999999999\t\n',
    );
    expect(stations.map(station => station.inOperation)).toEqual([
      true,
      false,
      false,
    ]);
  });

  it('skips a byte order mark and empty lines', () => {
    const stations = parseStationList(
      String.fromCharCode(0xfeff) +
        '7654301\tTest\t3501\t14001\t199604011200\t\r\n\r\n',
    );
    expect(stations.map(station => station.number)).toEqual(['7654301']);
  });

  it('reads the fixture', () => {
    expect(parseStationList(FIXTURE)).toHaveLength(8);
  });

  it('rejects a line with four columns', () => {
    expect(() => {
      parseStationList(
        '7654301\tTest\t3501\t14001\t199604011200\t\n7654302\tTest\t3501\n',
      );
    }).toThrow(/line 2/);
  });

  it('rejects a station listed twice', () => {
    expect(() => {
      parseStationList(
        '7654301\tTest\t3501\t14001\t199604011200\t\n' +
          '7654301\tMoved\t3530\t14030\t199604011200\t202001011200\n',
      );
    }).toThrow(/line 2.*7654301/);
  });

  it('rejects a station number that is not seven digits', () => {
    for (const number of ['765430', '76543012', '=7654301', '7654,301']) {
      expect(() => {
        parseStationList(`${number}\tTest\t3501\t14030\t199604011200\t\n`);
      }).toThrow(/line 1: .*seven digits/);
    }
  });

  it('rejects a line of tabs only', () => {
    expect(() => {
      parseStationList('7654301\tTest\t3501\t14001\t199604011200\t\n\t\t\t\n');
    }).toThrow(/line 2/);
  });

  it('rejects a list without stations', () => {
    for (const text of ['', '\r\n\r\n', String.fromCharCode(0xfeff)]) {
      expect(() => {
        parseStationList(text);
      }).toThrow(/no stations/);
    }
  });

  it('rejects a coordinate that is not degrees and minutes', () => {
    expect(() => {
      parseStationList('7654301\tTest\t3560\t14001\t199604011200\t\n');
    }).toThrow(/line 1/);
  });

  it('rejects a latitude or longitude out of range', () => {
    expect(() => {
      parseStationList('7654301\tTest\t9100\t14001\t199604011200\t\n');
    }).toThrow(/line 1: latitude/);
    expect(() => {
      parseStationList('7654301\tTest\t3501\t18100\t199604011200\t\n');
    }).toThrow(/line 1: longitude/);
  });
});
