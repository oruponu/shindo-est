// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {manifestValue, modelUsesArv} from './manifest';

const BYTE_ORDER_MARK = String.fromCharCode(0xfeff);

describe('manifestValue', () => {
  it('reads the value of a key', () => {
    expect(manifestValue('model_id=a\narv_source=b c\n', 'arv_source')).toBe(
      'b c',
    );
  });

  it('accepts a byte order mark and CR LF', () => {
    const manifest = `${BYTE_ORDER_MARK}model_id=a\r\narv_source=none\r\n`;
    expect(manifestValue(manifest, 'model_id')).toBe('a');
    expect(manifestValue(manifest, 'arv_source')).toBe('none');
  });

  it('skips empty lines', () => {
    expect(manifestValue('\nmodel_id=a\n\n', 'model_id')).toBe('a');
  });

  it('keeps an equals sign in the value', () => {
    expect(
      manifestValue('training_conditions=x=1\n', 'training_conditions'),
    ).toBe('x=1');
  });

  it('returns null for a missing key', () => {
    expect(manifestValue('model_id=a\n', 'arv_source')).toBeNull();
  });
});

describe('modelUsesArv', () => {
  const usesArv = (manifest: string) =>
    modelUsesArv({manifest, usesStationTerm: false});
  const termModelUsesArv = (manifest: string) =>
    modelUsesArv({manifest, usesStationTerm: true});

  it('reads an arv_source starting with none as not using ARV', () => {
    expect(usesArv('model_id=a\narv_source=none (x)\n')).toBe(false);
    expect(usesArv('arv_source=none\n')).toBe(false);
  });

  it('treats any other arv_source as using ARV', () => {
    expect(usesArv('arv_source=Cabinet Office ...\n')).toBe(true);
    // Only the lower-case form is part of the format.
    expect(usesArv('arv_source=None\n')).toBe(true);
  });

  it('treats a manifest without arv_source as using ARV', () => {
    expect(usesArv('model_id=a\n')).toBe(true);
  });

  it('never treats a model that takes the station term as using ARV', () => {
    expect(termModelUsesArv('arv_source=none\n')).toBe(false);
    expect(termModelUsesArv('arv_source=Cabinet Office ...\n')).toBe(false);
    expect(termModelUsesArv('model_id=a\n')).toBe(false);
  });
});
