// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The classes of each station, for the list of stations and the
 * card of the chosen station.
 */

import {Classes, MethodClasses} from './compare';
import {STATUS_OK} from './intensity';
import type {Method} from './layout';
import {Messages} from './messages';
import {SiteSet} from './sites';
import {Station} from './stations';

/** The classes of one station. */
export interface StationRow {
  number: string;
  /** The name, without the mark that the station list puts after some. */
  name: string;
  /** The class on each map, in the order of the maps, -1 for none. */
  classes: ReadonlyMap<Method, number>;
}

/** The mark after the names of stations that others run. */
const NAME_MARK = '\uff0a';
const LOWEST_LISTED_CLASS = 1;
const MISSING_CLASS_TEXT = '—';

/** Returns the class of a site, or -1 where the method gave none. */
function classAt(classes: MethodClasses | undefined, index: number): number {
  return index >= 0 && classes?.status[index] === STATUS_OK
    ? classes.intensityClass[index]
    : -1;
}

/**
 * Returns the row of a station at an index of the sites, which is -1 if the
 * sites lack it.
 */
function rowAt(
  station: Station,
  index: number,
  maps: readonly Method[],
  classes: Classes,
  observations: ReadonlyMap<string, number>,
): StationRow {
  return {
    number: station.number,
    name: station.name.endsWith(NAME_MARK)
      ? station.name.slice(0, -NAME_MARK.length)
      : station.name,
    classes: new Map(
      maps.map(method => [
        method,
        method === 'observed'
          ? (observations.get(station.number) ?? -1)
          : classAt(classes.get(method), index),
      ]),
    ),
  };
}

/**
 * Returns the stations with a class of 1 or more on any map: the highest
 * observed first if the record is shown, then the highest predicted on each
 * map from left to right.
 * @param observations The observed class of each station number, which counts
 *     only when the maps have the record.
 */
export function stationRows(
  sites: SiteSet,
  maps: readonly Method[],
  classes: Classes,
  observations: ReadonlyMap<string, number>,
): StationRow[] {
  const keys = [
    ...maps.filter(method => method === 'observed'),
    ...maps.filter(method => method !== 'observed'),
  ];
  return sites.stations
    .map((station, index) => rowAt(station, index, maps, classes, observations))
    .filter(row =>
      [...row.classes.values()].some(value => value >= LOWEST_LISTED_CLASS),
    )
    .sort((a, b) => {
      for (const method of keys) {
        // rowAt gives every row an entry for each map.
        const difference = b.classes.get(method)! - a.classes.get(method)!;
        if (difference !== 0) {
          return difference;
        }
      }
      return a.number.localeCompare(b.number);
    });
}

/**
 * Returns the row of one station, which may be missing from the sites when
 * it was observed but not predicted at.
 */
export function stationRow(
  station: Station,
  sites: SiteSet,
  maps: readonly Method[],
  classes: Classes,
  observations: ReadonlyMap<string, number>,
): StationRow {
  const index = sites.stations.findIndex(
    candidate => candidate.number === station.number,
  );
  return rowAt(station, index, maps, classes, observations);
}

/** Returns the label of a class, or a dash for -1. */
export function classText(intensityClass: number, messages: Messages): string {
  return intensityClass < 0
    ? MISSING_CLASS_TEXT
    : messages.classLabels[intensityClass];
}

/** Returns text with its width and case folded, for searching. */
function foldForSearch(text: string): string {
  return text.normalize('NFKC').toLowerCase();
}

/**
 * Returns whether every word of a query is part of a station's name, ignoring
 * case and the width of characters. An empty query matches every name.
 */
export function matchesStationName(name: string, query: string): boolean {
  const folded = foldForSearch(name);
  return foldForSearch(query)
    .split(/\s+/)
    .filter(word => word !== '')
    .every(word => folded.includes(word));
}
