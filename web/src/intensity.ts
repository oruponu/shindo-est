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

/** The color of each class number, 0 to 9. */
export const COLORS: readonly string[] = [
  '#d9d9d9',
  '#9fd3e6',
  '#4fb3d9',
  '#2a9d8f',
  '#e9c46a',
  '#f4a261',
  '#e76f51',
  '#c1121f',
  '#7a0e17',
  '#3d0a52',
];
