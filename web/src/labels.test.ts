// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import type {ModelEntry} from './hosted';
import {methodClassName, methodName} from './labels';
import {LOCAL_MODEL} from './layout';
import {en} from './locales/en';
import {ja} from './locales/ja';

const MODELS: readonly ModelEntry[] = [
  {
    id: 'a',
    file: 'a.bin',
    name: {ja: 'First (ja)', en: 'First'},
    shown: true,
  },
  {
    id: 'b',
    file: 'b.bin',
    name: {ja: 'Second (ja)', en: 'Second'},
    shown: false,
  },
];

describe('methodName', () => {
  it('names a served model as its entry does in the language', () => {
    expect(methodName('model:a', MODELS, en, 'en')).toBe('First');
    expect(methodName('model:b', MODELS, ja, 'ja')).toBe('Second (ja)');
  });

  it('names a model read from a file', () => {
    expect(methodName(LOCAL_MODEL, MODELS, en, 'en')).toBe('Loaded model');
    expect(methodName(LOCAL_MODEL, MODELS, ja, 'ja')).toBe(ja.methodLocalModel);
  });

  it('names a model that is not listed by its id', () => {
    expect(methodName('model:gone', MODELS, en, 'en')).toBe('gone');
  });

  it('names the record and the equation', () => {
    expect(methodName('observed', MODELS, en, 'en')).toBe(en.methodObserved);
    expect(methodName('equation', MODELS, ja, 'ja')).toBe(ja.methodEquation);
  });
});

describe('methodClassName', () => {
  it('colors every model alike', () => {
    expect(methodClassName('observed')).toBe('measured');
    expect(methodClassName('equation')).toBe('relation');
    expect(methodClassName('model:a')).toBe('learned');
    expect(methodClassName(LOCAL_MODEL)).toBe('learned');
  });
});
