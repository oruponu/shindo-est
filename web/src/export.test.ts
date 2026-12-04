// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {predictionCsv} from './export';
import {SiteSet} from './sites';

const SITES: SiteSet = {
  stations: [
    {
      number: '7654301',
      name: 'A',
      latitude: 35.1,
      longitude: 140.1,
      inOperation: true,
    },
    {
      number: '7654302',
      name: 'B',
      latitude: 35.2,
      longitude: 140.2,
      inOperation: true,
    },
  ],
  latitude: Float64Array.of(35.1, 35.2),
  longitude: Float64Array.of(140.1, 140.2),
  arv: Float64Array.of(1.5, 2),
  withoutArv: 0,
  withoutPosition: 0,
};

describe('predictionCsv', () => {
  it('writes shortest round-trip numbers', () => {
    const csv = predictionCsv(SITES, {
      status: Int32Array.of(0, 0),
      intensityClass: Int32Array.of(4, 0),
      instrumental: Float64Array.of(0.1 + 0.2, 0.25),
      probability: Float64Array.of(1, 1e-7),
      regression: Float64Array.of(3.5, -0.5),
    });
    expect(csv).toBe(
      'number,latitude,longitude,arv,status,intensity_class,instrumental,' +
        'probability,regression\n' +
        '7654301,35.1,140.1,1.5,0,4,0.30000000000000004,1,3.5\n' +
        '7654302,35.2,140.2,2,0,0,0.25,1e-7,-0.5\n',
    );
  });

  it('writes NaN for a site without a value', () => {
    const csv = predictionCsv(SITES, {
      status: Int32Array.of(0, 2),
      intensityClass: Int32Array.of(1, -1),
      instrumental: Float64Array.of(0.5, NaN),
      probability: Float64Array.of(0.5, NaN),
      regression: Float64Array.of(0.5, NaN),
    });
    expect(csv.split('\n')[2]).toBe('7654302,35.2,140.2,2,2,-1,NaN,NaN,NaN');
  });
});
