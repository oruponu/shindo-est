// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Reads the quake files that training.replay writes.
 */

import type {Language} from './i18n';

/** A hypocenter as the page passes it to the model. */
export interface Hypocenter {
  /** The latitude in degrees. */
  latitude: number;
  /** The longitude in degrees. */
  longitude: number;
  /** The depth in kilometers. */
  depth: number;
  /** The JMA magnitude. */
  magnitude: number;
}

/** A quake with the classes observed at stations. */
export interface Quake {
  /** The database ID of the quake. */
  id: string;
  /** The origin time in Japan Standard Time, as ISO 8601 text. */
  originTime: string;
  /** The name of the epicenter region, in Japanese. */
  epicenterName: string;
  /** The JMA English name of the epicenter region, or null without one. */
  epicenterNameEn: string | null;
  /** The hypocenter as the file gives it. */
  hypocenter: Hypocenter;
  /** The source of the data, to show on the page. */
  source: string;
  /** The stations in operation at the origin time. */
  operating: string[];
  /** The observed class, 1 to 9, of each station that recorded one. */
  observations: Map<string, number>;
  /** The number of observations left out as their station is not operating. */
  unmatchedStations: number;
  /** The number of observations left out as their class was not known. */
  unknownClasses: number;
}

/** The format that a quake file names. */
export const QUAKE_FORMAT = 'shindo-est-quake-1';
const STATION = /^\d{7}$/;
// An ISO 8601 time with seconds and an offset, as training.replay writes it.
const ORIGIN_TIME =
  /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$/;
const LOWEST_CLASS = 1;
const HIGHEST_CLASS = 9;
const HYPOCENTER_FIELDS = ['latitude', 'longitude', 'depth', 'magnitude'];
/** The largest absolute latitude in degrees. */
export const LATITUDE_LIMIT = 90;
/** The largest absolute longitude in degrees. */
export const LONGITUDE_LIMIT = 180;

type Json = Record<string, unknown>;

/**
 * Reads a quake file.
 * @throws {Error} The text is not a quake file. The message names the field
 *     that is wrong.
 */
export function parseQuake(text: string): Quake {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new Error('the file is not JSON');
  }
  const file = object(value, 'the file');
  if (file.format !== QUAKE_FORMAT) {
    throw new Error(`the format is not ${QUAKE_FORMAT}`);
  }
  const hypocenterFile = object(file.hypocenter, 'hypocenter');
  const finite = HYPOCENTER_FIELDS.map(field =>
    finiteNumber(hypocenterFile[field], `hypocenter.${field}`),
  );
  checkRange(finite[0], LATITUDE_LIMIT, 'hypocenter.latitude');
  checkRange(finite[1], LONGITUDE_LIMIT, 'hypocenter.longitude');
  return {
    id: textField(file.id, 'id'),
    originTime: originTime(file.origin_time),
    epicenterName: textField(file.epicenter_name, 'epicenter_name'),
    epicenterNameEn:
      file.epicenter_name_en === undefined
        ? null
        : nonEmptyText(file.epicenter_name_en, 'epicenter_name_en'),
    hypocenter: {
      latitude: finite[0],
      longitude: finite[1],
      depth: finite[2],
      magnitude: finite[3],
    },
    source: textField(file.source, 'source'),
    operating: stationList(file.operating),
    observations: observations(file.observations),
    unmatchedStations: count(file.unmatched_stations, 'unmatched_stations'),
    unknownClasses: count(file.unknown_classes, 'unknown_classes'),
  };
}

/**
 * Returns the name of a quake's epicenter region in a language, or the
 * Japanese name in English when the file has no English name.
 */
export function epicenterName(quake: Quake, language: Language): string {
  return language === 'en'
    ? (quake.epicenterNameEn ?? quake.epicenterName)
    : quake.epicenterName;
}

/** Returns a value that must be a JSON object. */
function object(value: unknown, field: string): Json {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new Error(`${field} is not an object`);
  }
  return value as Json;
}

/** Returns a value that must be a string. */
function textField(value: unknown, field: string): string {
  if (typeof value !== 'string') {
    throw new Error(`${field} is not text`);
  }
  return value;
}

/** Returns a field that must be text with at least one character. */
function nonEmptyText(value: unknown, field: string): string {
  const text = textField(value, field);
  if (text === '') {
    throw new Error(`${field} is empty`);
  }
  return text;
}

/** Returns an origin time, which must be ISO 8601 text of a real time. */
function originTime(value: unknown): string {
  const text = textField(value, 'origin_time');
  if (!ORIGIN_TIME.test(text) || Number.isNaN(Date.parse(text))) {
    throw new Error('origin_time is not an ISO 8601 time');
  }
  return text;
}

/** Returns a value that must be a finite number. */
function finiteNumber(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error(`${field} is not a finite number`);
  }
  return value;
}

/** Checks that a value lies from -bound to bound. */
function checkRange(value: number, bound: number, field: string): void {
  if (Math.abs(value) > bound) {
    throw new Error(`${field} is not from -${bound} to ${bound}`);
  }
}

/** Returns a value that must be a whole number of 0 or more. */
function count(value: unknown, field: string): number {
  if (!Number.isInteger(value) || (value as number) < 0) {
    throw new Error(`${field} is not a whole number of 0 or more`);
  }
  return value as number;
}

/** Returns the operating stations, which must be unique 7-digit numbers. */
function stationList(value: unknown): string[] {
  if (!Array.isArray(value)) {
    throw new Error('operating is not a list');
  }
  const seen = new Set<string>();
  for (const number of value) {
    if (typeof number !== 'string' || !STATION.test(number)) {
      throw new Error(`operating holds ${JSON.stringify(number)}`);
    }
    if (seen.has(number)) {
      throw new Error(`operating lists ${number} twice`);
    }
    seen.add(number);
  }
  return [...seen];
}

/** Returns the observed class of each station. */
function observations(value: unknown): Map<string, number> {
  if (!Array.isArray(value)) {
    throw new Error('observations is not a list');
  }
  const classes = new Map<string, number>();
  for (const item of value) {
    const observation = object(item, 'an observation');
    const station = observation.station;
    if (typeof station !== 'string' || !STATION.test(station)) {
      throw new Error(
        `observations hold the station ${JSON.stringify(station)}`,
      );
    }
    if (classes.has(station)) {
      throw new Error(`observations list ${station} twice`);
    }
    const intensityClass = observation.class;
    if (
      !Number.isInteger(intensityClass) ||
      (intensityClass as number) < LOWEST_CLASS ||
      (intensityClass as number) > HIGHEST_CLASS
    ) {
      throw new Error(
        `the class ${JSON.stringify(intensityClass)} of ${station} is not ` +
          `${LOWEST_CLASS} to ${HIGHEST_CLASS}`,
      );
    }
    classes.set(station, intensityClass as number);
  }
  return classes;
}
