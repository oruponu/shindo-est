// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {equationComputed, panelsFor, shownMaps, tabbedMap} from './panels';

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
      maps: ['observed', 'model', 'equation'],
      tabs: true,
      rows: ['model', 'equation'],
      scoring: 'comparison',
      equationToggle: 'on',
    });
  });

  it('hides the equation of a past quake when it is turned off', () => {
    expect(panelsFor('past', 40, false)).toEqual({
      maps: ['observed', 'model'],
      tabs: true,
      rows: ['model'],
      scoring: 'comparison',
      equationToggle: 'off',
    });
  });

  it('disables the equation for a past quake deeper than 150 km', () => {
    expect(panelsFor('past', 151, true)).toEqual({
      maps: ['observed', 'model'],
      tabs: true,
      rows: ['model'],
      scoring: 'comparison',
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

describe('tabbedMap', () => {
  it('keeps the chosen map while the panels show it', () => {
    expect(tabbedMap(panelsFor('past', 40, true), 'observed')).toBe('observed');
    expect(tabbedMap(panelsFor('past', 40, true), 'equation')).toBe('equation');
  });

  it('turns to the model when the chosen map is gone', () => {
    expect(tabbedMap(panelsFor('past', 40, false), 'equation')).toBe('model');
    expect(tabbedMap(panelsFor('scenario', 30, true), 'observed')).toBe(
      'model',
    );
  });
});

describe('shownMaps', () => {
  it('shows every map of the panels on a wide screen', () => {
    expect(shownMaps(panelsFor('past', 40, true), 'model', false)).toEqual([
      'observed',
      'model',
      'equation',
    ]);
  });

  it('shows only the tabbed map on a phone', () => {
    expect(shownMaps(panelsFor('past', 40, true), 'observed', true)).toEqual([
      'observed',
    ]);
    expect(shownMaps(panelsFor('past', 40, false), 'equation', true)).toEqual([
      'model',
    ]);
  });
});
