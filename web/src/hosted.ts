// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Reads the list of the data served with the page, which the
 * page loads on its own when it is hosted.
 */

import {Field} from './files';

/** The format that a data index names. */
export const DATA_FORMAT = 'shindo-est-data-1';

/** The data served with the page, by file name in the data directory. */
export interface DataIndex {
  format: typeof DATA_FORMAT;
  /** The model file. */
  model: string;
  /** The station list. */
  stations: string;
  /**
   * The date of the station list as YYYY-MM-DD: the stations in operation
   * now are those in operation on this date.
   */
  stationListDate: string;
  /** The quake files, at least one. The first is chosen first. */
  quakes: string[];
}

/** Fetches a URL, as fetch does. */
export type Fetcher = (url: string) => Promise<Response>;

/**
 * Fetches the data index from the page's own origin. It asks for JSON only,
 * since the Vite dev server answers a request for a missing file with the
 * page otherwise.
 */
export const indexFetcher: Fetcher = url =>
  fetch(url, {mode: 'same-origin', headers: {Accept: 'application/json'}});

export const dataFetcher: Fetcher = url => fetch(url, {mode: 'same-origin'});

const DATA_DIRECTORY = 'data/';
const INDEX_URL = `${DATA_DIRECTORY}index.json`;
const HTTP_NOT_FOUND = 404;
// A file name in the data directory: no directory, drive, or scheme.
const FILE_NAME = /^[A-Za-z0-9._-]+$/;
const DATE = /^(\d{4})-(\d{2})-(\d{2})$/;

type Json = Record<string, unknown>;

/**
 * Reads a data index.
 * @throws {Error} The text is not a data index. The message names the field
 *     that is wrong.
 */
export function parseDataIndex(text: string): DataIndex {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new Error('the index is not JSON');
  }
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new Error('the index is not an object');
  }
  const index = value as Json;
  if (index.format !== DATA_FORMAT) {
    throw new Error(`the format is not ${DATA_FORMAT}`);
  }
  if (!Array.isArray(index.quakes)) {
    throw new Error('quakes is not a list');
  }
  if (index.quakes.length === 0) {
    throw new Error('quakes lists no quake file');
  }
  return {
    format: DATA_FORMAT,
    model: fileName(index.model, 'model'),
    stations: fileName(index.stations, 'stations'),
    stationListDate: date(index.stationListDate, 'stationListDate'),
    quakes: index.quakes.map((name: unknown, position) =>
      fileName(name, `quakes[${position}]`),
    ),
  };
}

/**
 * Fetches and reads the data index.
 * @return The index, or null if the page is served without one.
 * @throws {Error} The request failed for another reason, or the index is not
 *     valid.
 */
export async function loadDataIndex(
  fetcher: Fetcher,
  url = INDEX_URL,
): Promise<DataIndex | null> {
  const response = await fetcher(url);
  if (response.status === HTTP_NOT_FOUND) {
    return null;
  }
  if (!response.ok) {
    throw new Error(`the server answered ${response.status}`);
  }
  return parseDataIndex(await response.text());
}

/**
 * Fetches a file of the data directory.
 * @throws {Error} The request failed.
 */
export async function fetchDataFile(
  fetcher: Fetcher,
  name: string,
): Promise<File> {
  const response = await fetcher(DATA_DIRECTORY + name);
  if (!response.ok) {
    throw new Error(`the server answered ${response.status}`);
  }
  return new File([await response.blob()], name);
}

/**
 * Keeps the files chosen by hand ahead of those the page loads on its own,
 * which may arrive later.
 */
export class AutoLoad {
  private readonly manual = new Set<Field>();

  markManual(field: Field): void {
    this.manual.add(field);
  }

  /**
   * Tells whether a file loaded on its own may still go to a field: only if
   * none was chosen there by hand.
   */
  shouldApply(field: Field): boolean {
    return !this.manual.has(field);
  }
}

/** Returns a value that must be the name of a file in the data directory. */
function fileName(value: unknown, field: string): string {
  if (typeof value !== 'string') {
    throw new Error(`${field} is not text`);
  }
  if (!FILE_NAME.test(value) || value === '.' || value === '..') {
    throw new Error(`${field} is not the name of a file in the directory`);
  }
  return value;
}

/** Returns a value that must be a date as YYYY-MM-DD. */
function date(value: unknown, field: string): string {
  const match = typeof value === 'string' ? DATE.exec(value) : null;
  if (match === null) {
    throw new Error(`${field} is not a date as YYYY-MM-DD`);
  }
  const [year, month, day] = match.slice(1).map(Number);
  const parsed = new Date(Date.UTC(year, month - 1, day));
  if (
    parsed.getUTCFullYear() !== year ||
    parsed.getUTCMonth() !== month - 1 ||
    parsed.getUTCDate() !== day
  ) {
    throw new Error(`${field} is not a date as YYYY-MM-DD`);
  }
  return match[0];
}
