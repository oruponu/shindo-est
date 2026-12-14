// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The JMA intensity classes as the page shows them.
 */

/** The status of a site that got an intensity, as the WebAssembly API gives. */
export const STATUS_OK = 0;

/** The status of the sites of a call out of scope. */
export const STATUS_OUT_OF_SCOPE = 1;

/** The status of a site whose input is invalid. */
export const STATUS_INVALID_INPUT = 2;

/** The label of each class number, 0 to 9. */
export const LABELS: readonly string[] = [
  '0',
  '1',
  '2',
  '3',
  '4',
  '5-',
  '5+',
  '6-',
  '6+',
  '7',
];

/**
 * The color of each class number, 0 to 9. Classes 1 and 2 are blue and green;
 * from class 3 onward, the colors run from yellow through red to dark indigo
 * and grow darker at each step, so that people with color vision deficiencies
 * can still tell the order by lightness. Class 0, which the maps do not draw,
 * is a pale blue-gray.
 */
export const COLORS: readonly string[] = [
  '#f2f7fc',
  '#a2d0ff',
  '#52db9b',
  '#e8cf23',
  '#fc911d',
  '#fb5b40',
  '#e43968',
  '#c4237a',
  '#7e2b90',
  '#322474',
];
