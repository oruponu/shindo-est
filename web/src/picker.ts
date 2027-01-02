// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Orders the quakes for the chooser, finds them by a query, and
 * steps from one to the next.
 */

import {Quake} from './quake';

/**
 * The last year of the training period of the hosted models. Quakes up to the
 * end of that year are listed apart, as they cannot be used to assess the
 * accuracy on unseen quakes. Review this year, and the chooser's group titles,
 * when the models change.
 */
export const TRAINING_END_YEAR = 2024;

/** The quakes after and during the training period, newest first. */
export interface QuakeGroups {
  after: Quake[];
  during: Quake[];
}

/** Returns the year of a quake's origin time. */
function originYear(quake: Quake): number {
  return Number(quake.originTime.slice(0, 4));
}

/** Returns whether the hosted model was trained on the quake's period. */
export function duringTraining(quake: Quake): boolean {
  return originYear(quake) <= TRAINING_END_YEAR;
}

/** Splits the quakes at the end of the training period, newest first. */
export function groupQuakes(quakes: readonly Quake[]): QuakeGroups {
  const newestFirst = [...quakes].sort(
    (a, b) => Date.parse(b.originTime) - Date.parse(a.originTime),
  );
  return {
    after: newestFirst.filter(quake => !duringTraining(quake)),
    during: newestFirst.filter(quake => duringTraining(quake)),
  };
}

/**
 * Returns text in the form searches compare: full-width letters and digits
 * made half-width, in lower case, without the marks that dates are written
 * with: slashes, dots, hyphens, and the kanji for year and month.
 */
function normalize(text: string): string {
  return text
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[/.-]|\u5e74|\u6708/g, '');
}

/**
 * Returns whether every word of a query is part of the quake's epicenter name,
 * in either language, or origin date, ignoring case. An empty query matches
 * every quake.
 */
export function matchesQuery(quake: Quake, query: string): boolean {
  const text = normalize(
    [
      quake.epicenterName,
      quake.epicenterNameEn ?? '',
      quake.originTime.slice(0, 10),
    ].join(' '),
  );
  return normalize(query)
    .split(/\s+/)
    .filter(word => word !== '')
    .every(word => text.includes(word));
}

/**
 * Returns the quake before (step -1) or after (step 1) the current one in the
 * chooser's order, after the training period first, or null at either end.
 */
export function neighbor(
  quakes: readonly Quake[],
  current: Quake,
  step: -1 | 1,
): Quake | null {
  const groups = groupQuakes(quakes);
  const order = [...groups.after, ...groups.during];
  const index = order.findIndex(quake => quake.id === current.id);
  if (index < 0) {
    return null;
  }
  return order[index + step] ?? null;
}
