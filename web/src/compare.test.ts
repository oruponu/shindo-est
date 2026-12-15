// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {
  BREAKDOWN_PARTS,
  BreakdownPart,
  MethodClasses,
  breakdownStations,
  compareMethods,
  scenarioCount,
  summarize,
} from './compare';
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
    epicenterNameEn: null,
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

/** Returns the classes of a method, ok wherever the class is 0 or more. */
function classes(values: number[]): MethodClasses {
  const intensityClass = Int32Array.from(values);
  const status = intensityClass.map(value =>
    value >= 0 ? STATUS_OK : STATUS_INVALID_INPUT,
  );
  return {status, intensityClass};
}

describe('compareMethods', () => {
  const numbers = ['7654301', '7654302', '7654303'];

  it('compares only the stations the equation computed', () => {
    const comparison = compareMethods(
      quake({'7654301': 4, '7654302': 3, '7654303': 2}, numbers),
      sites(numbers),
      classes([4, 2, 9]),
      classes([3, 3, -1]),
    );
    expect(comparison.compared).toBe(2);
    expect(comparison.model).toMatchObject({
      sameClass: 0.5,
      withinOne: 1,
      maxClass: 4,
    });
    expect(comparison.equation).toMatchObject({
      sameClass: 0.5,
      withinOne: 1,
      maxClass: 3,
    });
  });

  it('counts the breakdown of each method on the same stations', () => {
    const comparison = compareMethods(
      quake({'7654301': 4, '7654302': 3, '7654303': 2}, numbers),
      sites([...numbers, '7654304', '7654305']),
      classes([4, 0, 2, 3, 0]),
      classes([3, 3, -1, 1, 1]),
    );
    expect(comparison.compared).toBe(2);
    expect(comparison.model).toMatchObject({
      sameCount: 1,
      withinOneCount: 1,
      belowOne: 1,
      unrecordedFelt: 1,
    });
    expect(comparison.equation).toMatchObject({
      sameCount: 1,
      withinOneCount: 2,
      belowOne: 0,
      unrecordedFelt: 2,
    });
  });

  it('compares the model and the observations without the equation', () => {
    const comparison = compareMethods(
      quake({'7654301': 4, '7654302': 3, '7654303': 2}, numbers),
      sites(numbers),
      classes([4, 2, -1]),
      null,
    );
    expect(comparison.compared).toBe(2);
    expect(comparison.model.sameClass).toBe(0.5);
    expect(comparison.equation).toBeNull();
  });

  it('counts observed 1 and predicted 0 as within one, not the same', () => {
    const comparison = compareMethods(
      quake({'7654301': 1}, ['7654301']),
      sites(['7654301']),
      classes([0]),
      classes([1]),
    );
    expect(comparison.model.sameClass).toBe(0);
    expect(comparison.model.withinOne).toBe(1);
    expect(comparison.equation?.sameClass).toBe(1);
  });

  it('does not compare stations that the database does not list', () => {
    const comparison = compareMethods(
      quake({'7654301': 3}, numbers),
      sites(numbers),
      classes([3, 5, 5]),
      classes([3, 5, 5]),
    );
    expect(comparison.compared).toBe(1);
    expect(comparison.notListed).toBe(2);
    expect(comparison.model.maxClass).toBe(3);
  });

  it('takes the observed maximum over all observations', () => {
    const comparison = compareMethods(
      quake({'7654301': 3, '7654309': 6}, numbers),
      sites(numbers),
      classes([3, 0, 0]),
      null,
    );
    expect(comparison.observedMax).toBe(6);
    expect(comparison.observedWithoutPrediction).toBe(1);
    expect(comparison.unmatched).toBe(2);
    expect(comparison.unknownClasses).toBe(1);
  });

  it('zero compared gives null fractions', () => {
    const comparison = compareMethods(
      quake({}, []),
      sites([]),
      classes([]),
      classes([]),
    );
    expect(comparison.compared).toBe(0);
    expect(comparison.observedMax).toBeNull();
    const empty = {
      sameClass: null,
      withinOne: null,
      maxClass: null,
      sameCount: 0,
      withinOneCount: 0,
      belowOne: 0,
      unrecordedFelt: 0,
    };
    expect(comparison.model).toEqual(empty);
    expect(comparison.equation).toEqual(empty);
  });
});

describe('scenarioCount', () => {
  it('counts the predicted, felt and strong stations and the maximum', () => {
    expect(scenarioCount(classes([0, 1, 5, 6, 9, -1]))).toEqual({
      predicted: 5,
      felt: 4,
      strong: 2,
      maxClass: 9,
    });
  });

  it('has no maximum without a computed station', () => {
    expect(scenarioCount(classes([-1]))).toEqual({
      predicted: 0,
      felt: 0,
      strong: 0,
      maxClass: null,
    });
  });
});

describe('breakdownStations', () => {
  const numbers = ['7654301', '7654302', '7654303', '7654304', '7654305'];
  const observed = quake(
    {'7654301': 4, '7654302': 3, '7654303': 2},
    numbers.slice(0, 3),
  );
  const model = classes([4, 0, 2, 3, 0]);
  const equation = classes([3, 3, -1, 1, 1]);

  /** Returns the sorted stations of a count of one method. */
  function stations(
    method: 'model' | 'equation',
    part: BreakdownPart,
    shownEquation: MethodClasses | null = equation,
  ): string[] {
    return [
      ...breakdownStations(
        observed,
        sites(numbers),
        model,
        shownEquation,
        method,
        part,
      ),
    ].sort();
  }

  it('takes the compared stations as the comparison does', () => {
    expect(stations('model', 'same')).toEqual(['7654301']);
    expect(stations('model', 'withinOne')).toEqual(['7654301']);
    expect(stations('model', 'belowOne')).toEqual(['7654302']);
    expect(stations('equation', 'same')).toEqual(['7654302']);
    expect(stations('equation', 'withinOne')).toEqual(['7654301', '7654302']);
    expect(stations('equation', 'belowOne')).toEqual([]);
  });

  it('takes the felt stations among all those predicted', () => {
    expect(stations('model', 'felt')).toEqual([
      '7654301',
      '7654303',
      '7654304',
    ]);
    expect(stations('model', 'unrecorded')).toEqual(['7654304']);
    expect(stations('equation', 'felt')).toEqual([
      '7654301',
      '7654302',
      '7654304',
      '7654305',
    ]);
    expect(stations('equation', 'unrecorded')).toEqual(['7654304', '7654305']);
  });

  it('compares the model alone without the equation', () => {
    expect(stations('model', 'same', null)).toEqual(['7654301', '7654303']);
    expect(stations('model', 'withinOne', null)).toEqual([
      '7654301',
      '7654303',
    ]);
    expect(stations('equation', 'felt', null)).toEqual([]);
  });

  it('takes the strong stations', () => {
    const strong = breakdownStations(
      quake({}, []),
      sites(['7654301', '7654302', '7654303', '7654304']),
      classes([5, 6, 9, -1]),
      null,
      'model',
      'strong',
    );
    expect([...strong].sort()).toEqual(['7654302', '7654303']);
  });

  it('has as many stations as each count of the breakdown', () => {
    const comparison = compareMethods(
      observed,
      sites(numbers),
      model,
      equation,
    );
    for (const method of ['model', 'equation'] as const) {
      const score = comparison[method];
      const count = scenarioCount(method === 'model' ? model : equation);
      const expected: Record<BreakdownPart, number | undefined> = {
        same: score?.sameCount,
        withinOne: score?.withinOneCount,
        belowOne: score?.belowOne,
        felt: count.felt,
        unrecorded: score?.unrecordedFelt,
        strong: count.strong,
      };
      for (const part of BREAKDOWN_PARTS) {
        expect(stations(method, part).length).toBe(expected[part]);
      }
    }
  });
});
