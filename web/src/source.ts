// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Reads the hypocenter that the reader types into the form.
 */

import {Hypocenter} from './quake';

/** The fields of the form, in the order it shows them. */
export const SOURCE_FIELDS = [
  'latitude',
  'longitude',
  'depth',
  'magnitude',
] as const;

/** A field of the form. */
export type SourceField = (typeof SOURCE_FIELDS)[number];

/** The hypocenter the fields give, or the first field that is not valid. */
export type SourceEntry = {hypocenter: Hypocenter} | {invalid: SourceField};

/**
 * Whether each field's value can be predicted with. A magnitude at or below 0
 * is not an error to the model, but it predicts nothing for one. The page
 * takes magnitudes below 10 and depths down to 700 km, about the deepest
 * quakes; a far greater depth would overflow the distances.
 */
const VALID: Record<SourceField, (value: number) => boolean> = {
  latitude: value => Math.abs(value) <= 90,
  longitude: value => Math.abs(value) <= 180,
  depth: value => value >= 0 && value <= 700,
  magnitude: value => value > 0 && value < 10,
};

/** Reads the typed fields, each of which must be a number in its range. */
export function readSource(
  values: Readonly<Record<SourceField, string>>,
): SourceEntry {
  const hypocenter: Hypocenter = {
    latitude: 0,
    longitude: 0,
    depth: 0,
    magnitude: 0,
  };
  for (const field of SOURCE_FIELDS) {
    const text = values[field].trim();
    const value = text === '' ? NaN : Number(text);
    if (!Number.isFinite(value) || !VALID[field](value)) {
      return {invalid: field};
    }
    hypocenter[field] = value;
  }
  return {hypocenter};
}
