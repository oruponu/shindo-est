// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {Method, choicesFor, mapsOf} from './layout';
import {
  Mode,
  Panels,
  equationComputed,
  panelsFor,
  shownMaps,
  tabbedMap,
} from './panels';

const THREE: readonly Method[] = ['observed', 'model:a', 'equation'];
const TWO: readonly Method[] = ['observed', 'model:a'];

function panelsAt(
  mode: Mode,
  depth: number,
  layout: readonly Method[] = THREE,
): Panels {
  return panelsFor(mode, mapsOf(layout, choicesFor(layout, mode, depth)));
}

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
    expect(panelsAt('past', 150)).toEqual({
      maps: ['observed', 'model:a', 'equation'],
      tabs: true,
      rows: ['model:a', 'equation'],
      scoring: 'comparison',
    });
  });

  it('hides the equation of a past quake when the maps lack it', () => {
    expect(panelsAt('past', 40, TWO)).toEqual({
      maps: ['observed', 'model:a'],
      tabs: true,
      rows: ['model:a'],
      scoring: 'comparison',
    });
  });

  it('leaves out the equation for a past quake deeper than 150 km', () => {
    expect(panelsAt('past', 151)).toEqual({
      maps: ['observed', 'model:a'],
      tabs: true,
      rows: ['model:a'],
      scoring: 'comparison',
    });
  });

  it('gives a row to each map but the observed one, in their order', () => {
    expect(
      panelsFor('past', ['equation', 'model:b', 'observed', 'model:a']).rows,
    ).toEqual(['equation', 'model:b', 'model:a']);
  });

  it('has no row when only the record is shown', () => {
    expect(panelsFor('past', ['observed'])).toEqual({
      maps: ['observed'],
      tabs: false,
      rows: [],
      scoring: 'comparison',
    });
  });

  it('shows predictions only for a scenario down to 150 km', () => {
    expect(panelsAt('scenario', 30)).toEqual({
      maps: ['model:a', 'equation'],
      tabs: true,
      rows: ['model:a', 'equation'],
      scoring: 'count',
    });
  });

  it('shows the model alone for a scenario deeper than 150 km', () => {
    expect(panelsAt('scenario', 200)).toEqual({
      maps: ['model:a'],
      tabs: false,
      rows: ['model:a'],
      scoring: 'count',
    });
  });
});

describe('tabbedMap', () => {
  it('keeps the chosen map while the panels show it', () => {
    const panels = panelsFor('past', THREE);
    expect(tabbedMap(panels, 'observed')).toBe('observed');
    expect(tabbedMap(panels, 'equation')).toBe('equation');
  });

  it('turns to the model when the chosen map is gone', () => {
    expect(tabbedMap(panelsAt('past', 40, TWO), 'equation')).toBe('model:a');
    expect(tabbedMap(panelsAt('scenario', 30), 'observed')).toBe('model:a');
  });

  it('turns to the first model in the order of the maps', () => {
    const panels = panelsFor('past', [
      'observed',
      'equation',
      'model:b',
      'model:a',
    ]);
    expect(tabbedMap(panels, 'model:local')).toBe('model:b');
  });

  it('turns to the first map when there is no model', () => {
    expect(
      tabbedMap(panelsFor('past', ['observed', 'equation']), 'model:a'),
    ).toBe('observed');
    expect(tabbedMap(panelsFor('scenario', ['equation']), 'observed')).toBe(
      'equation',
    );
  });
});

describe('shownMaps', () => {
  it('shows every map of the panels on a wide screen', () => {
    expect(
      shownMaps(panelsFor('past', THREE), 'model:a', /* phone= */ false),
    ).toEqual(['observed', 'model:a', 'equation']);
  });

  it('shows only the tabbed map on a phone', () => {
    expect(
      shownMaps(panelsFor('past', THREE), 'observed', /* phone= */ true),
    ).toEqual(['observed']);
    expect(
      shownMaps(
        panelsFor('past', ['observed', 'model:a']),
        'equation',
        /* phone= */ true,
      ),
    ).toEqual(['model:a']);
  });
});
