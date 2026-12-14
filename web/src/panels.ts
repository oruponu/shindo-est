// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Which maps and rows of results the page shows, for each mode
 * and depth.
 */

/** The deepest hypocenter, in kilometers, that the equation is computed for. */
export const EQUATION_DEPTH_LIMIT = 150;

/** A source of classes that the page can show on a map. */
export type Method = 'model' | 'equation' | 'observed';

/**
 * A past quake as recorded, a past quake whose hypocenter was edited, or a
 * hypocenter entered by hand.
 */
export type Mode = 'past' | 'edited' | 'scenario';

/** What the page shows. */
export interface Panels {
  /** The maps, from left to right. */
  maps: Method[];
  /** Whether a phone shows tabs to switch between the maps. */
  tabs: boolean;
  /** The methods that get a row of results. */
  rows: Array<'model' | 'equation'>;
  /** Whether the results compare with the observed classes or count. */
  scoring: 'comparison' | 'count';
  /** The state of the check box that shows the equation. */
  equationToggle: 'on' | 'off' | 'disabled';
}

/** Returns whether the equation is computed for a hypocenter's depth. */
export function equationComputed(depth: number): boolean {
  return 0 <= depth && depth <= EQUATION_DEPTH_LIMIT;
}

/** Returns what the page shows. */
export function panelsFor(
  mode: Mode,
  depth: number,
  showEquation: boolean,
): Panels {
  const computed = equationComputed(depth);
  const shown = computed && showEquation;
  const maps: Method[] = ['model'];
  if (shown) {
    maps.push('equation');
  }
  if (mode !== 'scenario') {
    maps.push('observed');
  }
  return {
    maps,
    tabs: maps.length > 1,
    rows: shown ? ['model', 'equation'] : ['model'],
    scoring: mode === 'past' ? 'comparison' : 'count',
    equationToggle: !computed ? 'disabled' : showEquation ? 'on' : 'off',
  };
}
