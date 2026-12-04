// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {summarize} from './compare';
import {Quake} from './quake';
import {SiteSet} from './sites';
import {Station} from './stations';
import {STATUS_OK} from './intensity';

const STATUS_INVALID_INPUT = 2;

/** Returns a station at no particular place. */
function station(number: string): Station {
  return {
    number,
    name: number,
    latitude: 35,
    longitude: 140,
    inOperation: true,
  };
}

/** Returns sites for the stations, with an ARV of 1 each. */
function sites(numbers: string[], withoutArv = 0): SiteSet {
  return {
    stations: numbers.map(station),
    latitude: new Float64Array(numbers.length).fill(35),
    longitude: new Float64Array(numbers.length).fill(140),
    arv: new Float64Array(numbers.length).fill(1),
    withoutArv,
    withoutPosition: 0,
  };
}

/** Returns a quake with the observed classes. */
function quake(observed: Record<string, number>, operating: string[]): Quake {
  return {
    id: '20260101120000',
    originTime: '2026-01-01T12:00:00.0+09:00',
    epicenterName: 'Test',
    hypocenter: {latitude: 35, longitude: 140, depth: 10, magnitude: 6},
    source: 'Test',
    operating,
    observations: new Map(Object.entries(observed)),
    unmatchedStations: 2,
    unknownClasses: 1,
  };
}

/** Returns statuses that are all ok. */
function ok(count: number): Int32Array {
  return new Int32Array(count).fill(STATUS_OK);
}

describe('summarize', () => {
  it('compares classes within one', () => {
    const summary = summarize(
      quake({'7654301': 5, '7654302': 4}, ['7654301', '7654302']),
      sites(['7654301', '7654302']),
      ok(2),
      Int32Array.from([6, 4]),
    );
    expect(summary.compared).toBe(2);
    expect(summary.sameClass).toBe(1);
    expect(summary.withinOne).toBe(2);
  });

  it('does not count a difference of two as within one', () => {
    const summary = summarize(
      quake({'7654301': 5}, ['7654301']),
      sites(['7654301']),
      ok(1),
      Int32Array.from([3]),
    );
    expect(summary.withinOne).toBe(0);
  });

  it('treats a predicted class 0 as below intensity 1', () => {
    const summary = summarize(
      quake({'7654301': 1}, ['7654301']),
      sites(['7654301']),
      ok(1),
      Int32Array.from([0]),
    );
    expect(summary.compared).toBe(1);
    expect(summary.sameClass).toBe(0);
    expect(summary.withinOne).toBe(1);
    expect(summary.predictedBelowOne).toBe(1);
  });

  it('counts observations without a prediction', () => {
    const summary = summarize(
      quake({'7654301': 3, '7654302': 3}, ['7654301', '7654302']),
      sites(['7654301']),
      ok(1),
      Int32Array.from([3]),
    );
    expect(summary.compared).toBe(1);
    expect(summary.observedWithoutPrediction).toBe(1);
  });

  it('counts an observation at an invalid site as without a prediction', () => {
    const summary = summarize(
      quake({'7654301': 3}, ['7654301']),
      sites(['7654301']),
      Int32Array.from([STATUS_INVALID_INPUT]),
      Int32Array.from([-1]),
    );
    expect(summary.compared).toBe(0);
    expect(summary.observedWithoutPrediction).toBe(1);
  });

  it('counts unlisted stations predicted as felt', () => {
    const summary = summarize(
      quake({}, ['7654301', '7654302']),
      sites(['7654301', '7654302']),
      ok(2),
      Int32Array.from([2, 0]),
    );
    expect(summary.notListed).toBe(2);
    expect(summary.notListedPredictedFelt).toBe(1);
    expect(summary.compared).toBe(0);
  });

  it('counts an unlisted station without a prediction as unlisted', () => {
    const summary = summarize(
      quake({}, ['7654301']),
      sites(['7654301']),
      Int32Array.from([STATUS_INVALID_INPUT]),
      Int32Array.from([-1]),
    );
    expect(summary.notListed).toBe(1);
    expect(summary.notListedPredictedFelt).toBe(0);
    expect(summary.compared).toBe(0);
  });

  it('copies unmatched stations and unknown classes', () => {
    const summary = summarize(quake({}, []), sites([]), ok(0), ok(0));
    expect(summary.unmatched).toBe(2);
    expect(summary.unknownClasses).toBe(1);
  });
});
