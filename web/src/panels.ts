// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Which rows of results and which maps on screen follow from the
 * maps of the layout.
 */

import type {Method, PredictedMethod} from './layout';

/** The deepest hypocenter, in kilometers, that the equation is computed for. */
export const EQUATION_DEPTH_LIMIT = 150;

/** A past quake as recorded, or a hypocenter entered by hand. */
export type Mode = 'past' | 'scenario';

/** What the page shows. */
export interface Panels {
  /** The maps, from left to right. */
  maps: Method[];
  /** Whether a phone shows tabs to switch between the maps. */
  tabs: boolean;
  /** The methods that get a row of results: the maps but the observed one. */
  rows: PredictedMethod[];
  /** Whether the results compare with the observed classes or count. */
  scoring: 'comparison' | 'count';
}

/** Returns whether the equation is computed for a hypocenter's depth. */
export function equationComputed(depth: number): boolean {
  return 0 <= depth && depth <= EQUATION_DEPTH_LIMIT;
}

/** Returns what the page shows for its maps. */
export function panelsFor(mode: Mode, maps: readonly Method[]): Panels {
  return {
    maps: [...maps],
    tabs: maps.length > 1,
    rows: maps.filter(method => method !== 'observed'),
    scoring: mode === 'past' ? 'comparison' : 'count',
  };
}

/**
 * Returns the map that a phone shows: the one chosen with the tabs, or when
 * the panels no longer show that one, the first model's, or else the first.
 */
export function tabbedMap(panels: Panels, chosen: Method): Method {
  if (panels.maps.includes(chosen)) {
    return chosen;
  }
  return panels.rows.find(method => method !== 'equation') ?? panels.maps[0];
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
