// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {
  BREAKDOWN_PARTS,
  BreakdownPart,
  Capture,
  MethodClasses,
  MethodScore,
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
      maxClass: 4,
    });
    expect(comparison.equation).toMatchObject({
      sameClass: 0.5,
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
    // Model: 4 - 4 = 0 and 0 - 3 = -3. Equation: 3 - 4 = -1 and 3 - 3 = 0.
    expect(comparison.model.differences).toEqual({
      under2: 1,
      under1: 0,
      same: 1,
      over1: 0,
      over2: 0,
    });
    expect(comparison.model.unrecordedFelt).toBe(1);
    expect(comparison.equation?.differences).toEqual({
      under2: 0,
      under1: 1,
      same: 1,
      over1: 0,
      over2: 0,
    });
    expect(comparison.equation?.unrecordedFelt).toBe(2);
  });

  it('rates the false alarms of each method among its felt predictions', () => {
    const comparison = compareMethods(
      quake({'7654301': 4, '7654302': 3, '7654303': 2}, numbers),
      sites([...numbers, '7654304', '7654305']),
      classes([4, 0, 2, 3, 0]),
      classes([3, 3, -1, 1, 1]),
    );
    // Model: felt at 7654301, 7654303 and 7654304; only 7654304 has no
    // record. Equation: felt at 7654301, 7654302, 7654304 and 7654305; the
    // last two have no record.
    expect(comparison.model.falseAlarm).toBeCloseTo(1 / 3);
    expect(comparison.equation?.falseAlarm).toBe(0.5);
  });

  it('rates false alarms without a compared station', () => {
    // The recorded station is not among the predicted sites.
    const comparison = compareMethods(
      quake({'7654301': 2}, numbers),
      sites(['7654302', '7654303']),
      classes([1, 0]),
      null,
    );
    expect(comparison.compared).toBe(0);
    expect(comparison.model.sameClass).toBeNull();
    expect(comparison.model.falseAlarm).toBe(1);
  });

  it('has no false alarm rate without a felt prediction', () => {
    const comparison = compareMethods(
      quake({'7654301': 1}, numbers),
      sites(numbers),
      classes([0, 0, 0]),
      null,
    );
    expect(comparison.model.falseAlarm).toBeNull();
  });

  it('counts a predicted 0 against an observed 1 as one class lower', () => {
    const comparison = compareMethods(
      quake({'7654301': 1}, ['7654301']),
      sites(['7654301']),
      classes([0]),
      classes([1]),
    );
    expect(comparison.model.differences.under1).toBe(1);
    expect(comparison.model.captures.capture1).toEqual({hits: 0, total: 1});
    expect(comparison.equation?.captures.capture1).toEqual({
      hits: 1,
      total: 1,
    });
  });

  it('captures each observed intensity', () => {
    const five = [...numbers, '7654304', '7654305'];
    const comparison = compareMethods(
      quake(
        {'7654301': 1, '7654302': 4, '7654303': 5, '7654304': 6, '7654305': 7},
        five,
      ),
      sites(five),
      classes([1, 3, 6, 5, 9]),
      null,
    );
    expect(comparison.model.captures).toEqual({
      capture1: {hits: 5, total: 5},
      capture4: {hits: 3, total: 4},
      capture5Lower: {hits: 3, total: 3},
      capture5Upper: {hits: 1, total: 2},
      capture6Lower: {hits: 1, total: 1},
    });
    expect(comparison.model.differences).toEqual({
      under2: 0,
      under1: 2,
      same: 1,
      over1: 1,
      over2: 1,
    });
  });

  it('scores the model alone without the equation', () => {
    const comparison = compareMethods(
      quake({'7654301': 4, '7654302': 3, '7654303': 2}, numbers),
      sites(numbers),
      classes([4, 0, 2]),
      null,
    );
    const differences = Object.values(comparison.model.differences);
    expect(differences.reduce((sum, count) => sum + count, 0)).toBe(3);
    expect(comparison.model.captures.capture1.total).toBe(3);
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

  it('counts observed 1 and predicted 0 as one class below, not the same', () => {
    const comparison = compareMethods(
      quake({'7654301': 1}, ['7654301']),
      sites(['7654301']),
      classes([0]),
      classes([1]),
    );
    expect(comparison.model.sameClass).toBe(0);
    expect(comparison.model.differences.under1).toBe(1);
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
    const none: Capture = {hits: 0, total: 0};
    const empty: MethodScore = {
      sameClass: null,
      maxClass: null,
      differences: {under2: 0, under1: 0, same: 0, over1: 0, over2: 0},
      captures: {
        capture1: none,
        capture4: none,
        capture5Lower: none,
        capture5Upper: none,
        capture6Lower: none,
      },
      unrecordedFelt: 0,
      falseAlarm: null,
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
    expect(stations('model', 'under2')).toEqual(['7654302']);
    expect(stations('model', 'under1')).toEqual([]);
    expect(stations('equation', 'same')).toEqual(['7654302']);
    expect(stations('equation', 'under1')).toEqual(['7654301']);
  });

  it('takes the observed stations of a capture for either method', () => {
    for (const method of ['model', 'equation'] as const) {
      expect(stations(method, 'capture1')).toEqual(['7654301', '7654302']);
      expect(stations(method, 'capture4')).toEqual(['7654301']);
      expect(stations(method, 'capture5Lower')).toEqual([]);
    }
    expect(stations('model', 'capture1', null)).toEqual([
      '7654301',
      '7654302',
      '7654303',
    ]);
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
    expect(stations('model', 'under2', null)).toEqual(['7654302']);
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
        under2: score?.differences.under2,
        under1: score?.differences.under1,
        same: score?.differences.same,
        over1: score?.differences.over1,
        over2: score?.differences.over2,
        capture1: score?.captures.capture1.total,
        capture4: score?.captures.capture4.total,
        capture5Lower: score?.captures.capture5Lower.total,
        capture5Upper: score?.captures.capture5Upper.total,
        capture6Lower: score?.captures.capture6Lower.total,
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
