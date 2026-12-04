// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {parseArvTable} from './arv';

const HEADER = 'number,arv\n';

describe('parseArvTable', () => {
  it('reads the ARV of each station', () => {
    const table = parseArvTable(HEADER + '7654301,1.5\n7654302,2.0\n');
    expect([...table]).toEqual([
      ['7654301', 1.5],
      ['7654302', 2.0],
    ]);
  });

  it('reads Windows line ends', () => {
    const table = parseArvTable(HEADER.replace('\n', '\r\n') + '7654301,1\r\n');
    expect(table.get('7654301')).toBe(1);
  });

  it('rejects another header', () => {
    for (const text of [
      '7654301\tTest\t3501\t14001\t199604011200\t\n',
      'number,value\n7654301,1.5\n',
    ]) {
      expect(() => {
        parseArvTable(text);
      }).toThrow(/header/);
    }
  });

  it('rejects a line without exactly two columns', () => {
    for (const line of ['7654301', '7654301,1.5,2.0']) {
      expect(() => {
        parseArvTable(HEADER + `${line}\n`);
      }).toThrow(/line 2/);
    }
  });

  it('rejects a value that is not a positive number', () => {
    for (const value of ['-1', '0', 'abc', '']) {
      expect(() => {
        parseArvTable(HEADER + `7654301,${value}\n`);
      }).toThrow(/line 2/);
    }
  });

  it('reads the exponent form that Python writes', () => {
    const table = parseArvTable(HEADER + '7654301,1e-05\n');
    expect(table.get('7654301')).toBe(0.00001);
  });

  it('rejects number forms that Python does not write', () => {
    for (const value of ['0x10', ' 1.5', '1_000', '.5']) {
      expect(() => {
        parseArvTable(HEADER + `7654301,${value}\n`);
      }).toThrow(/line 2/);
    }
  });

  it('rejects a station listed twice', () => {
    expect(() => {
      parseArvTable(HEADER + '7654301,1.0\n7654301,1.1\n');
    }).toThrow(/line 3/);
  });
});
