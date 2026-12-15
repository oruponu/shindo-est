// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Chooses the stations to predict and their columns for the
 * model.
 */

import {Quake} from './quake';
import {Station} from './stations';

/** The stations to predict, with one element per station in each column. */
export interface SiteSet {
  /** The stations, in the order of the columns. */
  stations: Station[];
  /** The latitude of each station in degrees. */
  latitude: Float64Array;
  /** The longitude of each station in degrees. */
  longitude: Float64Array;
  /** The ARV of each station. */
  arv: Float64Array;
  /** Chosen stations left out because they have no ARV. */
  withoutArv: number;
  /** Chosen station numbers left out because the station list lacks them. */
  withoutPosition: number;
}

/**
 * Returns the stations in operation now that have an ARV, for a scenario.
 * @param stations The station list, whose order the sites keep.
 * @param arv The ARV of each station number.
 */
export function scenarioSites(
  stations: Station[],
  arv: ReadonlyMap<string, number>,
): SiteSet {
  return siteSet(
    stations.filter(station => station.inOperation),
    arv,
    /* withoutPosition= */ 0,
  );
}

/**
 * Returns the stations in operation at the origin time of a quake that have
 * an ARV, skipping and counting numbers missing from the station list.
 * @param stations The station list, which gives the positions.
 * @param arv The ARV of each station number.
 * @return The sites, in the order of the quake's operating stations.
 */
export function quakeSites(
  stations: Station[],
  arv: ReadonlyMap<string, number>,
  quake: Quake,
): SiteSet {
  const byNumber = new Map(stations.map(station => [station.number, station]));
  const chosen: Station[] = [];
  for (const number of quake.operating) {
    const station = byNumber.get(number);
    if (station !== undefined) {
      chosen.push(station);
    }
  }
  return siteSet(chosen, arv, quake.operating.length - chosen.length);
}

/**
 * Returns an ARV of 1.0 for every station, which models trained without the
 * ARV take in place of a table.
 */
export function uniformArv(stations: Station[]): Map<string, number> {
  return new Map(stations.map(station => [station.number, 1]));
}

/** Returns the columns of the chosen stations that have an ARV. */
function siteSet(
  chosen: Station[],
  arv: ReadonlyMap<string, number>,
  withoutPosition: number,
): SiteSet {
  const stations: Station[] = [];
  const values: number[] = [];
  for (const station of chosen) {
    const value = arv.get(station.number);
    if (value !== undefined) {
      stations.push(station);
      values.push(value);
    }
  }
  return {
    stations,
    latitude: Float64Array.from(stations, station => station.latitude),
    longitude: Float64Array.from(stations, station => station.longitude),
    arv: Float64Array.from(values),
    withoutArv: chosen.length - stations.length,
    withoutPosition,
  };
}
