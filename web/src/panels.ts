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

/** A past quake as recorded, or a hypocenter entered by hand. */
export type Mode = 'past' | 'scenario';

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
  const maps: Method[] =
    mode === 'scenario' ? ['model'] : ['observed', 'model'];
  if (shown) {
    maps.push('equation');
  }
  return {
    maps,
    tabs: maps.length > 1,
    rows: shown ? ['model', 'equation'] : ['model'],
    scoring: mode === 'past' ? 'comparison' : 'count',
    equationToggle: !computed ? 'disabled' : showEquation ? 'on' : 'off',
  };
}

/**
 * Returns the map that a phone shows: the one chosen with the tabs, or the
 * model's when the panels no longer show that one.
 */
export function tabbedMap(panels: Panels, chosen: Method): Method {
  return panels.maps.includes(chosen) ? chosen : 'model';
}

/**
 * Returns the maps on screen: every map of the panels, or on a phone the one
 * chosen with the tabs.
 */
export function shownMaps(
  panels: Panels,
  chosen: Method,
  phone: boolean,
): Method[] {
  return phone ? [tabbedMap(panels, chosen)] : panels.maps;
}
