// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Reads the JMA station list, code_p.dat.
 */

import {LATITUDE_LIMIT, LONGITUDE_LIMIT} from './quake';

/** A station in the station list. */
export interface Station {
  /** The 7-digit station number. */
  number: string;
  /** The name, as published. */
  name: string;
  /** The latitude in degrees, from whole minutes. */
  latitude: number;
  /** The longitude in degrees, from whole minutes. */
  longitude: number;
  /** Whether the station is in operation now. */
  inOperation: boolean;
}

const COLUMNS = 5;
const NUMBER = /^\d{7}$/;
const DEGREES_MINUTES = /^(\d+)(\d{2})$/;
const START = /^\d{12}$/;
const UNKNOWN_YEAR = '9999';
const MINUTES_PER_DEGREE = 60;
const BYTE_ORDER_MARK = String.fromCharCode(0xfeff);

/**
 * Reads code_p.dat, a tab-separated list of the number, the name, the
 * latitude and the longitude in degrees and minutes (DDMM and DDDMM), the
 * start of operation (YYYYMMDDhhmm), and its end, empty while the station
 * operates. A station is in operation when its start is a date whose year is
 * not 9999 (unknown) and its end is empty.
 * @return The stations in the order of the file.
 * @throws {Error} A line has fewer than five columns, a station number that
 *     is not seven digits, a coordinate that is not degrees and minutes or is
 *     beyond 90 degrees of latitude or 180 of longitude, or a number listed
 *     before, or the file lists no stations. The message names the line,
 *     except when no stations are listed.
 */
export function parseStationList(text: string): Station[] {
  const stations: Station[] = [];
  const numbers = new Set<string>();
  const body = text.startsWith(BYTE_ORDER_MARK) ? text.slice(1) : text;
  body.split('\n').forEach((rawLine, index) => {
    const line = rawLine.replace(/\r$/, '');
    if (line === '') {
      return;
    }
    let station: Station;
    try {
      station = readStation(line.split('\t'));
    } catch (error) {
      throw new Error(`line ${index + 1}: ${(error as Error).message}`);
    }
    if (numbers.has(station.number)) {
      throw new Error(
        `line ${index + 1}: station ${station.number} appears twice`,
      );
    }
    numbers.add(station.number);
    stations.push(station);
  });
  if (stations.length === 0) {
    throw new Error('the file lists no stations');
  }
  return stations;
}

/** Reads the columns of one station. */
function readStation(columns: string[]): Station {
  if (columns.length < COLUMNS) {
    throw new Error(`${columns.length} columns instead of at least ${COLUMNS}`);
  }
  const number = columns[0].trim();
  if (!NUMBER.test(number)) {
    throw new Error(`the station number ${number} is not seven digits`);
  }
  const start = columns[4].trim();
  const end = (columns[5] ?? '').trim();
  return {
    number,
    name: columns[1],
    latitude: degrees(columns[2], LATITUDE_LIMIT, 'latitude'),
    longitude: degrees(columns[3], LONGITUDE_LIMIT, 'longitude'),
    inOperation:
      START.test(start) && !start.startsWith(UNKNOWN_YEAR) && end === '',
  };
}

/**
 * Converts degrees and minutes (DDMM or DDDMM) to degrees.
 * @param limit The largest number of degrees.
 * @param field The name of the coordinate, for the message.
 */
function degrees(text: string, limit: number, field: string): number {
  const match = DEGREES_MINUTES.exec(text.trim());
  if (match === null || Number(match[2]) >= MINUTES_PER_DEGREE) {
    throw new Error(
      `${field} ${JSON.stringify(text)} is not degrees and minutes`,
    );
  }
  const value = Number(match[1]) + Number(match[2]) / MINUTES_PER_DEGREE;
  if (value > limit) {
    throw new Error(`${field} ${JSON.stringify(text)} is beyond ${limit}`);
  }
  return value;
}
