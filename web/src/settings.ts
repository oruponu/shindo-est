// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The data that the settings dialog reads from files, the
 * timing of predictions and the lines that report it, and the name of the CSV
 * file that the dialog saves.
 */

import type {ModelEntry} from './hosted';
import {Language, formatCount} from './i18n';
import type {Messages} from './messages';
import {Quake} from './quake';
import {uniformArv} from './sites';
import {Station} from './stations';

/** The runs made before the timed ones, so that those find the model warm. */
export const WARM_UP_RUNS = 3;
/** The runs whose times are taken. */
export const TIMED_RUNS = 20;

/** Returns the median of values, of which there is at least one. */
export function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
}

/**
 * Makes a run several times to warm up, then times each of the timed runs.
 * @param now Returns the time in milliseconds.
 * @return The median time of the timed runs, in milliseconds.
 */
export function timeRuns(
  run: () => void,
  now: () => number = () => performance.now(),
): number {
  for (let i = 0; i < WARM_UP_RUNS; i++) {
    run();
  }
  const times: number[] = [];
  for (let i = 0; i < TIMED_RUNS; i++) {
    const start = now();
    run();
    times.push(now() - start);
  }
  return median(times);
}

/** The median time of a model and its count of sites, or why timing failed. */
export type Timing = {milliseconds: number; sites: number} | {reason: string};

/** Drops the timing results of the models that are not shown. */
export function dropTimings<M>(
  timings: Map<M, Timing>,
  shown: readonly M[],
): void {
  for (const model of timings.keys()) {
    if (!shown.includes(model)) {
      timings.delete(model);
    }
  }
}

/**
 * Returns a line for each model shown that was timed, in the order shown: the
 * time taken, or why the timing failed.
 */
export function timingLines<M>(
  timings: ReadonlyMap<M, Timing>,
  shown: ReadonlyArray<{model: M; name: string}>,
  messages: Messages,
  language: Language,
): string[] {
  return shown.flatMap(({model, name}) => {
    const timing = timings.get(model);
    if (timing === undefined) {
      return [];
    }
    return 'reason' in timing
      ? [messages.settingsTimingFailed(name, timing.reason)]
      : [
          messages.settingsTimed(
            name,
            timing.milliseconds.toFixed(2),
            formatCount(timing.sites, language),
          ),
        ];
  });
}

/**
 * Returns the name of the CSV file of a prediction.
 * @param quakeId The ID of the quake as recorded, or null for a scenario.
 */
export function csvName(quakeId: string | null, offset: number): string {
  const parts = ['predictions', quakeId ?? 'scenario'];
  if (offset !== 0) {
    parts.push(`offset-${offset}`);
  }
  return `${parts.join('-')}.csv`;
}

/** The data the page predicts with, of a model of type M. */
export interface PageData<M> {
  /** The models served with the page. */
  models: readonly ModelEntry[];
  /**
   * The model read from a file, or null. One that does not take the ARV of
   * each site takes 1.0.
   */
  local: {model: M; usesArv: boolean} | null;
  /** The ARV table read from a file, or null. */
  arvTable: ReadonlyMap<string, number> | null;
  stations: Station[];
  /**
   * The date of the station list as YYYY-MM-DD, or null for a list read from
   * a file.
   */
  stationListDate: string | null;
  quakes: Quake[];
}

/** A file read and ready to join the data. */
export type LoadedData<M> =
  | {field: 'model'; model: M; usesArv: boolean}
  | {field: 'arv'; table: ReadonlyMap<string, number>}
  | {field: 'station'; stations: Station[]}
  | {field: 'quake'; quake: Quake};

/** The data once a file has joined it. */
export interface Joined<M> {
  data: PageData<M>;
  /** A model that takes the ARV, held until an ARV table is read. */
  waiting: M | null;
  /** The models that the file replaced, which have no use any more. */
  dropped: M[];
}

/**
 * Joins a file read to the data. A model that takes the ARV waits for an ARV
 * table and is used once one is read; any other model is used at once. A
 * station list replaces the one before, and a quake joins the quakes or
 * replaces the one with its ID.
 * @param waiting The model that waits for an ARV table, or null.
 */
export function joinLoaded<M>(
  data: PageData<M>,
  waiting: M | null,
  loaded: LoadedData<M>,
): Joined<M> {
  switch (loaded.field) {
    case 'model': {
      const dropped = waiting === null ? [] : [waiting];
      if (loaded.usesArv && data.arvTable === null) {
        return {data, waiting: loaded.model, dropped};
      }
      const replaced = data.local === null ? [] : [data.local.model];
      return {
        data: {
          ...data,
          local: {model: loaded.model, usesArv: loaded.usesArv},
        },
        waiting: null,
        dropped: [...replaced, ...dropped],
      };
    }
    case 'arv': {
      const next = {...data, arvTable: loaded.table};
      if (waiting === null) {
        return {data: next, waiting, dropped: []};
      }
      return {
        data: {...next, local: {model: waiting, usesArv: true}},
        waiting: null,
        dropped: data.local === null ? [] : [data.local.model],
      };
    }
    case 'station':
      return {
        data: {...data, stations: loaded.stations, stationListDate: null},
        waiting,
        dropped: [],
      };
    case 'quake': {
      const quakes = data.quakes.filter(quake => quake.id !== loaded.quake.id);
      const index = data.quakes.findIndex(
        quake => quake.id === loaded.quake.id,
      );
      quakes.splice(index === -1 ? quakes.length : index, 0, loaded.quake);
      return {data: {...data, quakes}, waiting, dropped: []};
    }
    default: {
      const unknown: never = loaded;
      throw new Error(`no field for ${JSON.stringify(unknown)}`);
    }
  }
}

/**
 * Returns the ARV of each station, the same for every method: the loaded table
 * if the model read from a file takes the ARV, and 1.0 at every station
 * otherwise.
 * @throws {Error} The model takes the ARV but no table was read.
 */
export function siteArv<M>(data: PageData<M>): ReadonlyMap<string, number> {
  if (!data.local?.usesArv) {
    return uniformArv(data.stations);
  }
  if (data.arvTable === null) {
    throw new Error('the model takes the ARV, but no ARV table was read');
  }
  return data.arvTable;
}
