// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Groups the quakes by the source of their data, for the dialog
 * of the full sources.
 */

import {Quake} from './quake';

/** The Seismic Intensity Database of the Japan Meteorological Agency. */
const DATABASE_URL = 'https://www.data.jma.go.jp/eqdb/data/shindo/';

/**
 * The source that training/replay.py writes into a quake file, with the date
 * the data were retrieved.
 */
const DATABASE_SOURCE = new RegExp(
  '^Japan Meteorological Agency, Seismic Intensity Database ' +
    `\\(${DATABASE_URL.replaceAll('.', '\\.')}\\), ` +
    'retrieved (\\d{4}-\\d{2}-\\d{2})$',
);

/** Quakes whose data share a source. */
export interface SourceGroup {
  /** The source, as the quake files give it. */
  source: string;
  /**
   * The date, as YYYY-MM-DD, the data were retrieved from the database, or
   * null for a source in another form.
   */
  retrieved: string | null;
  /** The quakes, in the order they were given. */
  quakes: Quake[];
}

/** Returns the retrieval date of a source from the database, if it is one. */
function retrievalDate(source: string): string | null {
  return DATABASE_SOURCE.exec(source)?.[1] ?? null;
}

/**
 * Groups quakes by their source, in the order the sources first appear, and
 * keeps the order of the quakes within each group.
 */
export function groupBySource(quakes: readonly Quake[]): SourceGroup[] {
  const groups = new Map<string, SourceGroup>();
  for (const quake of quakes) {
    let group = groups.get(quake.source);
    if (group === undefined) {
      group = {
        source: quake.source,
        retrieved: retrievalDate(quake.source),
        quakes: [],
      };
      groups.set(quake.source, group);
    }
    group.quakes.push(quake);
  }
  return [...groups.values()];
}
