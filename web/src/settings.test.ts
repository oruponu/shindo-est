// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {TIMED_RUNS, WARM_UP_RUNS, csvName, median, timeRuns} from './settings';

describe('median', () => {
  it('takes the middle value of an odd count', () => {
    expect(median([5, 1, 3])).toBe(3);
  });

  it('takes the mean of the two middle values of an even count', () => {
    expect(median([4, 1, 3, 2])).toBe(2.5);
  });
});

describe('timeRuns', () => {
  it('warms up, then returns the median of the timed runs', () => {
    let clock = 0;
    let runs = 0;
    const median = timeRuns(
      () => {
        runs += 1;
        // Each timed run takes as many milliseconds as its number.
        clock += runs > WARM_UP_RUNS ? runs - WARM_UP_RUNS : 100;
      },
      () => clock,
    );
    expect(runs).toBe(WARM_UP_RUNS + TIMED_RUNS);
    expect(median).toBe((TIMED_RUNS + 1) / 2);
  });
});

describe('csvName', () => {
  it('names the quake and leaves out an offset of 0', () => {
    expect(csvName('20260728162715', 0)).toBe('predictions-20260728162715.csv');
  });

  it('names a scenario and its offset', () => {
    expect(csvName(null, 0.2)).toBe('predictions-scenario-offset-0.2.csv');
  });
});
