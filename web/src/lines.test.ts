// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {Summary} from './compare';
import {
  STATUS_INVALID_INPUT,
  STATUS_OK,
  STATUS_OUT_OF_SCOPE,
} from './intensity';
import {predictionText, summaryLines} from './lines';
import {SiteSet} from './sites';

/** Returns sites at no particular place with the counts left out. */
function sites(count: number, withoutArv = 0, withoutPosition = 0): SiteSet {
  return {
    stations: Array.from({length: count}, (_element, index) => ({
      number: String(index),
      name: String(index),
      latitude: 35,
      longitude: 140,
      inOperation: true,
    })),
    latitude: new Float64Array(count).fill(35),
    longitude: new Float64Array(count).fill(140),
    arv: new Float64Array(count).fill(1),
    withoutArv,
    withoutPosition,
  };
}

describe('predictionText', () => {
  it('reports the sites and the time', () => {
    const status = Int32Array.of(STATUS_OK, STATUS_OK);
    expect(predictionText(sites(2), status, 1.25)).toBe('2 sites, 1.3 ms');
  });

  it('names the stations left out', () => {
    const status = Int32Array.of(STATUS_OK);
    expect(predictionText(sites(1, 2), status, 1)).toBe(
      '1 site, 1.0 ms (2 stations without an ARV left out)',
    );
    expect(predictionText(sites(1, 0, 1), status, 1)).toBe(
      '1 site, 1.0 ms (1 station not in the station list left out)',
    );
    expect(predictionText(sites(1, 2, 1), status, 1)).toBe(
      '1 site, 1.0 ms (2 stations without an ARV and 1 not in the station ' +
        'list left out)',
    );
  });

  it('says why sites got no intensity', () => {
    const outOfScope = Int32Array.of(STATUS_OUT_OF_SCOPE, STATUS_OUT_OF_SCOPE);
    expect(predictionText(sites(2), outOfScope, 1)).toBe(
      '2 sites, 1.0 ms; out of scope at 2 sites, as the model needs a ' +
        'magnitude above 0',
    );
    const invalid = Int32Array.of(STATUS_OK, STATUS_INVALID_INPUT);
    expect(predictionText(sites(2), invalid, 1)).toBe(
      '2 sites, 1.0 ms; invalid input at 1 site',
    );
  });
});

describe('summaryLines', () => {
  const summary: Summary = {
    compared: 4,
    sameClass: 2,
    withinOne: 3,
    predictedBelowOne: 1,
    observedWithoutPrediction: 5,
    notListed: 1200,
    notListedPredictedFelt: 7,
    unmatched: 0,
    unknownClasses: 0,
  };

  it('gives the reasons a station may have no prediction', () => {
    expect(summaryLines(summary, /* usesArv= */ true)).toEqual([
      'Compared 4 stations: same class 50.0%, within one class 75.0%.',
      'Predicted below intensity 1 among them: 1',
      'Observed without a prediction (not in the station list, no ARV, or ' +
        'no result): 5',
      'Sites not listed in the database: 1,200 (predicted at intensity 1 or ' +
        'more: 7)',
      'Observations at stations not in operation: 0',
      'Observations of an unknown class: 0',
    ]);
  });

  it('leaves out the ARV as a reason for a model without it', () => {
    expect(summaryLines(summary, /* usesArv= */ false)[2]).toBe(
      'Observed without a prediction (not in the station list or no ' +
        'result): 5',
    );
  });
});
