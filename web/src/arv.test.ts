// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {parseArvTable} from './arv';

const HEADER = 'number,cabinet_office,jshis\n';

describe('parseArvTable', () => {
  it('keeps the cabinet office column', () => {
    const table = parseArvTable(HEADER + '7654301,1.5,2.0\n');
    expect(table.get('7654301')).toBe(1.5);
  });

  it('skips stations without a cabinet office ARV', () => {
    const table = parseArvTable(HEADER + '7654302,,2.0\n');
    expect(table.has('7654302')).toBe(false);
  });

  it('reads Windows line ends', () => {
    const table = parseArvTable(
      HEADER.replace('\n', '\r\n') + '7654301,1,\r\n',
    );
    expect(table.get('7654301')).toBe(1);
  });

  it('rejects another header', () => {
    expect(() => {
      parseArvTable('7654301\tTest\t3501\t14001\t199604011200\t\n');
    }).toThrow(/header/);
  });

  it('rejects a value that is not a positive number', () => {
    expect(() => {
      parseArvTable(HEADER + '7654301,-1,\n');
    }).toThrow(/line 2/);
    expect(() => {
      parseArvTable(HEADER + '7654301,abc,\n');
    }).toThrow(/line 2/);
  });

  it('reads the exponent form that Python writes', () => {
    const table = parseArvTable(HEADER + '7654301,1e-05,\n');
    expect(table.get('7654301')).toBe(0.00001);
  });

  it('rejects number forms that Python does not write', () => {
    for (const value of ['0x10', ' 1.5', '1_000', '.5']) {
      expect(() => {
        parseArvTable(HEADER + `7654301,${value},\n`);
      }).toThrow(/line 2/);
    }
  });

  it('rejects a station listed twice', () => {
    expect(() => {
      parseArvTable(HEADER + '7654301,1.0,\n7654301,1.1,\n');
    }).toThrow(/line 3/);
  });
});
