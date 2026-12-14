// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The two views of the maps: near the epicenter, and all the
 * points that the maps draw.
 */

import {EQUATION_DEPTH_LIMIT} from './panels';
import {Hypocenter} from './quake';

/** A box of [[west, south], [east, north]], in degrees. */
export type Bounds = [[number, number], [number, number]];

/** The box of Japan that the maps show before a quake is picked. */
export const JAPAN: Bounds = [
  [122, 24],
  [154, 46],
];

const RADIANS = Math.PI / 180;

/** The near views that the prototype fixed for these three quakes. */
const FIXED_NEAR_VIEWS: ReadonlyMap<string, Bounds> = new Map([
  [
    '20260728162715',
    [
      [129.28, 30.91],
      [132.22, 34.35],
    ],
  ],
  [
    '20260420165258',
    [
      [138.94, 36.45],
      [143.44, 42.23],
    ],
  ],
  [
    '20261101071501',
    [
      [136.3, 32.6],
      [142.9, 41.1],
    ],
  ],
]);

// For other quakes, nearView() spans MIN_SPAN to MAX_SPAN degrees of Mercator
// y each way, growing with magnitude and depth, and WIDTH_RATIO times as many
// of longitude.
const MIN_SPAN = 0.8;
const MAX_SPAN = 5.3;
const WIDTH_RATIO = 0.95;

function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(value, high));
}

/** The Mercator y of a latitude, scaled to degrees at the equator. */
function mercatorY(latitude: number): number {
  return Math.asinh(Math.tan(latitude * RADIANS)) / RADIANS;
}

/** Returns the latitude of a Mercator y, the inverse of mercatorY. */
function latitudeOf(y: number): number {
  return Math.atan(Math.sinh(y * RADIANS)) / RADIANS;
}

/** Above this magnitude, the felt area reaches far beyond the near view. */
const ALL_VIEW_MAGNITUDE = 8;
/** The quakes that the prototype opened on all the points. */
const ALL_VIEW_QUAKES: ReadonlySet<string> = new Set(['20251208231510']);

/**
 * Returns whether the maps open on all the points of a quake rather than near
 * its epicenter: for a quake deeper than the equation is computed for, above
 * M 8, or one the prototype opened that way.
 */
export function opensOnAll(
  hypocenter: Hypocenter,
  quakeId: string | null,
): boolean {
  return (
    hypocenter.depth > EQUATION_DEPTH_LIMIT ||
    hypocenter.magnitude > ALL_VIEW_MAGNITUDE ||
    (quakeId !== null && ALL_VIEW_QUAKES.has(quakeId))
  );
}

/** Returns the box around the epicenter. */
export function nearView(
  hypocenter: Hypocenter,
  quakeId: string | null,
): Bounds {
  const fixed = quakeId === null ? undefined : FIXED_NEAR_VIEWS.get(quakeId);
  if (fixed !== undefined) {
    return fixed;
  }
  const span = clamp(
    0.85 * 2 ** ((hypocenter.magnitude - 5) * 0.76) + hypocenter.depth / 100,
    MIN_SPAN,
    MAX_SPAN,
  );
  const y = mercatorY(hypocenter.latitude);
  return [
    [hypocenter.longitude - WIDTH_RATIO * span, latitudeOf(y - span)],
    [hypocenter.longitude + WIDTH_RATIO * span, latitudeOf(y + span)],
  ];
}

/**
 * Returns the smallest box that holds the points, as [longitude, latitude],
 * and the epicenter.
 */
export function allView(
  points: ReadonlyArray<[number, number]>,
  epicenter: [number, number],
): Bounds {
  let [west, south] = epicenter;
  let [east, north] = epicenter;
  for (const [longitude, latitude] of points) {
    west = Math.min(west, longitude);
    east = Math.max(east, longitude);
    south = Math.min(south, latitude);
    north = Math.max(north, latitude);
  }
  return [
    [west, south],
    [east, north],
  ];
}
