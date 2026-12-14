// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {Hypocenter} from './quake';
import {allView, nearView, opensOnAll} from './view';

const RADIANS = Math.PI / 180;

function mercatorY(latitude: number): number {
  return Math.asinh(Math.tan(latitude * RADIANS)) / RADIANS;
}

function hypocenter(magnitude: number, depth: number): Hypocenter {
  return {latitude: 35, longitude: 140, depth, magnitude};
}

describe('nearView', () => {
  it('returns the boxes the prototype fixed for three quakes', () => {
    const anyHypocenter = hypocenter(7, 10);
    expect(nearView(anyHypocenter, '20260728162715')).toEqual([
      [129.28, 30.91],
      [132.22, 34.35],
    ]);
    expect(nearView(anyHypocenter, '20260420165258')).toEqual([
      [138.94, 36.45],
      [143.44, 42.23],
    ]);
    expect(nearView(anyHypocenter, '20261101071501')).toEqual([
      [136.3, 32.6],
      [142.9, 41.1],
    ]);
  });

  it('spans 0.95 degrees around a shallow M 5.0', () => {
    const [[west, south], [east, north]] = nearView(hypocenter(5, 10), null);
    expect(west).toBeCloseTo(140 - 0.95 * 0.95, 10);
    expect(east).toBeCloseTo(140 + 0.95 * 0.95, 10);
    expect(mercatorY(south)).toBeCloseTo(mercatorY(35) - 0.95, 10);
    expect(mercatorY(north)).toBeCloseTo(mercatorY(35) + 0.95, 10);
  });

  it('keeps the span between 0.8 and 5.3 degrees', () => {
    const [[smallWest], [smallEast]] = nearView(hypocenter(2, 0), null);
    expect(smallEast - smallWest).toBeCloseTo(2 * 0.95 * 0.8, 10);
    const [[largeWest], [largeEast]] = nearView(hypocenter(9, 600), null);
    expect(largeEast - largeWest).toBeCloseTo(2 * 0.95 * 5.3, 10);
  });

  it('computes the box for other quakes', () => {
    const [[west, south], [east, north]] = nearView(
      hypocenter(7, 50),
      '20000101000000',
    );
    const span = 0.85 * 2 ** (2 * 0.76) + 0.5;
    expect(west).toBeCloseTo(140 - 0.95 * span, 10);
    expect(east).toBeCloseTo(140 + 0.95 * span, 10);
    expect(mercatorY(south)).toBeCloseTo(mercatorY(35) - span, 10);
    expect(mercatorY(north)).toBeCloseTo(mercatorY(35) + span, 10);
  });

  it('computes the box for an id named like an object property', () => {
    expect(nearView(hypocenter(5, 10), 'constructor')).toEqual(
      nearView(hypocenter(5, 10), null),
    );
  });
});

describe('allView', () => {
  it('holds every point and the epicenter', () => {
    expect(
      allView(
        [
          [139, 36],
          [141.5, 34],
        ],
        [140, 37.5],
      ),
    ).toEqual([
      [139, 34],
      [141.5, 37.5],
    ]);
  });

  it('is the epicenter alone without points', () => {
    expect(allView([], [140, 35])).toEqual([
      [140, 35],
      [140, 35],
    ]);
  });
});

describe('opensOnAll', () => {
  it('opens near the epicenter of a shallow quake up to M 8', () => {
    expect(opensOnAll(hypocenter(8, 150), '20260728162715')).toBe(false);
  });

  it('opens on all the points of a deep or great quake', () => {
    expect(opensOnAll(hypocenter(6, 151), null)).toBe(true);
    expect(opensOnAll(hypocenter(8.1, 10), null)).toBe(true);
  });

  it('opens on all the points of the quake the prototype did', () => {
    expect(opensOnAll(hypocenter(7, 50), '20251208231510')).toBe(true);
  });
});
