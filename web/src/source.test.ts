// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {ja} from './locales/ja';
import {SOURCE_FIELDS, SourceField, readSource} from './source';

/** A valid hypocenter, as the reader would type it into the form. */
const TYPED: Record<SourceField, string> = {
  latitude: '35',
  longitude: '139.5',
  depth: '30',
  magnitude: '7.0',
};

describe('readSource', () => {
  it('reads the typed fields as a hypocenter', () => {
    expect(readSource(TYPED)).toEqual({
      hypocenter: {latitude: 35, longitude: 139.5, depth: 30, magnitude: 7},
    });
  });

  it('reads the limits of each range as valid', () => {
    const edges: Record<SourceField, string> = {
      latitude: '-90',
      longitude: '180',
      depth: '0',
      magnitude: '0.1',
    };
    expect(readSource(edges)).toEqual({
      hypocenter: {latitude: -90, longitude: 180, depth: 0, magnitude: 0.1},
    });
    expect(readSource({...TYPED, magnitude: '9.99'})).toEqual({
      hypocenter: {latitude: 35, longitude: 139.5, depth: 30, magnitude: 9.99},
    });
    expect(readSource({...TYPED, depth: '700'})).toEqual({
      hypocenter: {latitude: 35, longitude: 139.5, depth: 700, magnitude: 7},
    });
  });

  it.each([
    ['latitude', '91'],
    ['longitude', '-180.5'],
    ['depth', '-1'],
    ['magnitude', ''],
    ['magnitude', '0'],
    ['magnitude', '10'],
    ['depth', 'deep'],
    ['depth', '700.1'],
    ['depth', '1e155'],
  ] as const)('names the %s field for %j, with a reason', (field, text) => {
    expect(readSource({...TYPED, [field]: text})).toEqual({invalid: field});
    expect(ja.sourceInvalid[field]).not.toBe('');
  });

  it('names the first invalid field in the order of the form', () => {
    expect(readSource({...TYPED, latitude: '91', depth: '-1'})).toEqual({
      invalid: 'latitude',
    });
    expect(SOURCE_FIELDS).toEqual([
      'latitude',
      'longitude',
      'depth',
      'magnitude',
    ]);
  });
});
