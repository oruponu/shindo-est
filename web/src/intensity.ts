// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The JMA intensity classes as the page shows them.
 */

/** The status of a site that got an intensity, as the WebAssembly API gives. */
export const STATUS_OK = 0;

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
 * The color of each class number, 0 to 9. Classes 1 to 9 grow darker in
 * steps of OKLab lightness above 0.06, from yellow through red to dark
 * purple; class 0, which the maps do not draw, is gray.
 */
export const COLORS: readonly string[] = [
  '#d9d9d9',
  '#fde68a',
  '#fcc65a',
  '#f9a03f',
  '#f2762e',
  '#e04c2b',
  '#c0292b',
  '#92172c',
  '#651233',
  '#3b0b38',
];
