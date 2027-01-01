// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {ModelPrediction, predictionCsv} from './export';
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

const HEADER =
  'model,model_id,number,latitude,longitude,arv,station_term,status,' +
  'intensity_class,instrumental,probability,regression';

function prediction(changes: Partial<ModelPrediction> = {}): ModelPrediction {
  return {
    id: 'station-term',
    modelId: 'jma-1',
    stationTerm: Float64Array.of(0, 0),
    columns: {
      status: Int32Array.of(0, 0),
      intensityClass: Int32Array.of(4, 0),
      instrumental: Float64Array.of(0.1 + 0.2, 0.25),
      probability: Float64Array.of(1, 1e-7),
      regression: Float64Array.of(3.5, -0.5),
    },
    ...changes,
  };
}

describe('predictionCsv', () => {
  it('writes numbers that keep their values when read back', () => {
    const csv = predictionCsv(SITES, [
      prediction({stationTerm: Float64Array.of(-0.1 - 0.2, 0.5)}),
    ]);
    expect(csv).toBe(
      `${HEADER}\n` +
        'station-term,jma-1,7654301,35.1,140.1,1.5,-0.30000000000000004,' +
        '0,4,0.30000000000000004,1,3.5\n' +
        'station-term,jma-1,7654302,35.2,140.2,2,0.5,0,0,0.25,1e-7,-0.5\n',
    );
  });

  it('writes NaN for a site without a value', () => {
    const csv = predictionCsv(SITES, [
      prediction({
        columns: {
          status: Int32Array.of(0, 2),
          intensityClass: Int32Array.of(1, -1),
          instrumental: Float64Array.of(0.5, NaN),
          probability: Float64Array.of(0.5, NaN),
          regression: Float64Array.of(0.5, NaN),
        },
      }),
    ]);
    expect(csv.split('\n')[2]).toBe(
      'station-term,jma-1,7654302,35.2,140.2,2,0,2,-1,NaN,NaN,NaN',
    );
  });

  it('groups the rows by model even when models share a model_id', () => {
    // A retrained model may have the model_id of the served one.
    const csv = predictionCsv(SITES, [prediction(), prediction({id: 'local'})]);
    const rows = csv.trimEnd().split('\n').slice(1);
    expect(rows.map(row => row.split(',').slice(0, 3))).toEqual([
      ['station-term', 'jma-1', '7654301'],
      ['station-term', 'jma-1', '7654302'],
      ['local', 'jma-1', '7654301'],
      ['local', 'jma-1', '7654302'],
    ]);
  });

  it('quotes a field that holds a comma and a double quote', () => {
    const csv = predictionCsv(SITES, [
      prediction({id: 'local', modelId: 'trial "B", again'}),
    ]);
    expect(csv.split('\n')[1]).toMatch(
      /^local,"trial ""B"", again",7654301,35\.1,/,
    );
  });

  it('quotes a field that holds a line break', () => {
    const csv = predictionCsv(SITES, [prediction({modelId: 'two\r\nlines'})]);
    expect(csv).toContain('station-term,"two\r\nlines",7654301,');
  });

  it.each(['=1+1', '+1', '-1', '@SUM(1)', '\uFF1D1+1', ' =1+1'])(
    'marks %j as text for spreadsheets',
    modelId => {
      const csv = predictionCsv(SITES, [prediction({modelId})]);
      expect(csv).toContain(`station-term,'${modelId},7654301,`);
    },
  );

  it('marks a formula that also needs quotes', () => {
    const csv = predictionCsv(SITES, [prediction({modelId: '=A1,"x"'})]);
    expect(csv.split('\n')[1]).toMatch(/^station-term,"'=A1,""x""",7654301,/);
  });

  it('leaves the id of a served model as it is', () => {
    const csv = predictionCsv(SITES, [prediction({id: '-trial'})]);
    expect(csv).toContain('\n-trial,jma-1,7654301,');
  });

  it('writes only the header without a model', () => {
    expect(predictionCsv(SITES, [])).toBe(`${HEADER}\n`);
  });
});
