// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {equationComputed, panelsFor} from './panels';

describe('equationComputed', () => {
  it('computes the equation down to 150 km', () => {
    expect(equationComputed(0)).toBe(true);
    expect(equationComputed(150)).toBe(true);
    expect(equationComputed(151)).toBe(false);
    expect(equationComputed(-1)).toBe(false);
  });
});

describe('panelsFor', () => {
  it('shows three maps for a past quake down to 150 km', () => {
    expect(panelsFor('past', 150, true)).toEqual({
      maps: ['model', 'equation', 'observed'],
      tabs: true,
      rows: ['model', 'equation'],
      scoring: 'comparison',
      equationToggle: 'on',
    });
  });

  it('hides the equation of a past quake when it is turned off', () => {
    expect(panelsFor('past', 40, false)).toEqual({
      maps: ['model', 'observed'],
      tabs: true,
      rows: ['model'],
      scoring: 'comparison',
      equationToggle: 'off',
    });
  });

  it('disables the equation for a past quake deeper than 150 km', () => {
    expect(panelsFor('past', 151, true)).toEqual({
      maps: ['model', 'observed'],
      tabs: true,
      rows: ['model'],
      scoring: 'comparison',
      equationToggle: 'disabled',
    });
  });

  it('counts instead of comparing for an edited quake', () => {
    expect(panelsFor('edited', 40, true)).toEqual({
      maps: ['model', 'equation', 'observed'],
      tabs: true,
      rows: ['model', 'equation'],
      scoring: 'count',
      equationToggle: 'on',
    });
  });

  it('disables the equation for an edited quake deeper than 150 km', () => {
    expect(panelsFor('edited', 200, true)).toEqual({
      maps: ['model', 'observed'],
      tabs: true,
      rows: ['model'],
      scoring: 'count',
      equationToggle: 'disabled',
    });
  });

  it('shows predictions only for a scenario down to 150 km', () => {
    expect(panelsFor('scenario', 30, true)).toEqual({
      maps: ['model', 'equation'],
      tabs: true,
      rows: ['model', 'equation'],
      scoring: 'count',
      equationToggle: 'on',
    });
  });

  it('shows the model alone for a scenario deeper than 150 km', () => {
    expect(panelsFor('scenario', 200, true)).toEqual({
      maps: ['model'],
      tabs: false,
      rows: ['model'],
      scoring: 'count',
      equationToggle: 'disabled',
    });
  });
});
