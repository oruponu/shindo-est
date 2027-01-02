// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Reads the list of the data served with the page, which the
 * page loads on its own when it is hosted.
 */

import {Field} from './files';
import type {Language} from './i18n';

/** The format that a data index names. */
export const DATA_FORMAT = 'shindo-est-data-2';

/** A model that the page serves. */
export interface ModelEntry {
  /** Lower-case letters, digits, and hyphens. No two models share it. */
  id: string;
  file: string;
  name: Readonly<Record<Language, string>>;
  /** Whether the first visit shows the model. */
  shown: boolean;
}

/** The data served with the page, by file name in the data directory. */
export interface DataIndex {
  format: typeof DATA_FORMAT;
  /** The models, at least one of which is shown. */
  models: ModelEntry[];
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
 * page otherwise. A cached index is confirmed with the server before use, so
 * that the page does not read one in a format it no longer knows.
 */
export const indexFetcher: Fetcher = url =>
  fetch(url, {
    mode: 'same-origin',
    cache: 'no-cache',
    headers: {Accept: 'application/json'},
  });

/** Fetches a data file from the page's own origin or the browser's cache. */
export const dataFetcher: Fetcher = url => fetch(url, {mode: 'same-origin'});

const DATA_DIRECTORY = 'data/';
const INDEX_URL = `${DATA_DIRECTORY}index.json`;
const HTTP_NOT_FOUND = 404;
// A file name in the data directory: no directory, drive, or scheme.
const FILE_NAME = /^[A-Za-z0-9._-]+$/;
const DATE = /^(\d{4})-(\d{2})-(\d{2})$/;
const MODEL_ID = /^[a-z0-9-]+$/;
// The id that stands for a model read from a file, which no served model has.
const LOCAL_MODEL_ID = 'local';

type Json = Record<string, unknown>;

/**
 * Reads a data index.
 * @throws {Error} The text is not a data index. The message names the field
 *     that is wrong.
 */
export function parseDataIndex(text: string): DataIndex {
  let index: unknown;
  try {
    index = JSON.parse(text);
  } catch {
    throw new Error('the index is not JSON');
  }
  if (!isObject(index)) {
    throw new Error('the index is not an object');
  }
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
    models: modelEntries(index.models),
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

function isObject(value: unknown): value is Json {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function modelEntries(value: unknown): ModelEntry[] {
  if (!Array.isArray(value)) {
    throw new Error('models is not a list');
  }
  if (value.length === 0) {
    throw new Error('models lists no model');
  }
  const ids = new Set<string>();
  const models = value.map((entry: unknown, position) => {
    const model = modelEntry(entry, `models[${position}]`);
    if (ids.has(model.id)) {
      throw new Error(`models[${position}].id is that of an earlier model`);
    }
    ids.add(model.id);
    return model;
  });
  if (!models.some(model => model.shown)) {
    throw new Error('models has no model that is shown');
  }
  return models;
}

function modelEntry(value: unknown, field: string): ModelEntry {
  if (!isObject(value)) {
    throw new Error(`${field} is not an object`);
  }
  const {id, name, shown} = value;
  if (typeof id !== 'string' || !MODEL_ID.test(id) || id === LOCAL_MODEL_ID) {
    throw new Error(`${field}.id is not the id of a served model`);
  }
  const file = fileName(value.file, `${field}.file`);
  if (!isObject(name)) {
    throw new Error(`${field}.name is not an object`);
  }
  if (typeof shown !== 'boolean') {
    throw new Error(`${field}.shown is not true or false`);
  }
  return {
    id,
    file,
    name: {
      ja: filledText(name.ja, `${field}.name.ja`),
      en: filledText(name.en, `${field}.name.en`),
    },
    shown,
  };
}

/** Returns a value that must be text that is not empty. */
function filledText(value: unknown, field: string): string {
  if (typeof value !== 'string' || value === '') {
    throw new Error(`${field} is not text or is empty`);
  }
  return value;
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
