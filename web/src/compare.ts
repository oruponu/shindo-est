// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Compares the predicted classes with those observed in a
 * quake.
 */

import {STATUS_OK} from './intensity';
import type {PredictedMethod} from './layout';
import {Quake} from './quake';
import {SiteSet} from './sites';

/** How the predicted classes compare with the observed ones. */
export interface Summary {
  /** Stations with an observed class and a prediction. */
  compared: number;
  /** Compared stations whose classes are the same. */
  sameClass: number;
  /** Compared stations whose classes differ by one or less. */
  withinOne: number;
  /** Compared stations predicted below intensity 1 (class 0). */
  predictedBelowOne: number;
  /** Stations with an observed class but no prediction. */
  observedWithoutPrediction: number;
  /** Chosen stations that the database does not list, predicted or not. */
  notListed: number;
  /** Unlisted stations predicted at intensity 1 or more. */
  notListedPredictedFelt: number;
  /** Observations at stations not in operation in the station list. */
  unmatched: number;
  /** Observations whose class was not known. */
  unknownClasses: number;
}

/**
 * Compares the predicted classes with the observed ones. A predicted class 0
 * (below intensity 1) is compared as a class, so it differs by one from an
 * observed intensity 1. Stations that the database does not list are not
 * compared, since they may have recorded below intensity 1 or nothing.
 * @param sites The predicted stations.
 * @param intensityClass The predicted class of each site, 0 to 9.
 */
export function summarize(
  quake: Quake,
  sites: SiteSet,
  status: Int32Array,
  intensityClass: Int32Array,
): Summary {
  const summary: Summary = {
    compared: 0,
    sameClass: 0,
    withinOne: 0,
    predictedBelowOne: 0,
    observedWithoutPrediction: 0,
    notListed: 0,
    notListedPredictedFelt: 0,
    unmatched: quake.unmatchedStations,
    unknownClasses: quake.unknownClasses,
  };
  const predicted = new Map<string, number>();
  sites.stations.forEach((station, index) => {
    if (status[index] === STATUS_OK) {
      predicted.set(station.number, intensityClass[index]);
    }
  });
  for (const [number, observed] of quake.observations) {
    const predictedClass = predicted.get(number);
    if (predictedClass === undefined) {
      summary.observedWithoutPrediction += 1;
      continue;
    }
    summary.compared += 1;
    const difference = Math.abs(predictedClass - observed);
    if (difference === 0) {
      summary.sameClass += 1;
    }
    if (difference <= 1) {
      summary.withinOne += 1;
    }
    if (predictedClass === 0) {
      summary.predictedBelowOne += 1;
    }
  }
  for (const station of sites.stations) {
    if (quake.observations.has(station.number)) {
      continue;
    }
    summary.notListed += 1;
    const predictedClass = predicted.get(station.number);
    if (predictedClass !== undefined && predictedClass >= 1) {
      summary.notListedPredictedFelt += 1;
    }
  }
  return summary;
}

/** The classes one method predicted at each site. */
export interface MethodClasses {
  /** The status of each site; only STATUS_OK sites have a class. */
  status: Int32Array;
  /** The class of each site, 0 to 9, or -1 where the method did not run. */
  intensityClass: Int32Array;
}

/**
 * The parts of the predicted class minus the observed one: two or more below,
 * one below, the same, one above, and two or more above.
 */
export const CLASS_DIFFERENCE_PARTS = [
  'under2',
  'under1',
  'same',
  'over1',
  'over2',
] as const;

/** One part of the predicted class minus the observed one. */
export type ClassDifferencePart = (typeof CLASS_DIFFERENCE_PARTS)[number];

/** The observed intensities whose capture is counted: 1, 4, 5-, 5+ and 6-. */
export const CAPTURE_PARTS = [
  'capture1',
  'capture4',
  'capture5Lower',
  'capture5Upper',
  'capture6Lower',
] as const;

/** One of the observed intensities whose capture is counted. */
export type CapturePart = (typeof CAPTURE_PARTS)[number];

/** The lowest class of each captured intensity. */
export const CAPTURE_CLASSES: Readonly<Record<CapturePart, number>> = {
  capture1: 1,
  capture4: 4,
  capture5Lower: 5,
  capture5Upper: 6,
  capture6Lower: 7,
};

/** How many of the stations that recorded an intensity were predicted at it. */
export interface Capture {
  /** Of the total, the stations predicted at the intensity or more. */
  hits: number;
  /** Compared stations that recorded the intensity or more. */
  total: number;
}

/** How one method's classes compare with the observed ones. */
export interface MethodScore {
  /** The fraction, 0 to 1, of compared stations in the observed class. */
  sameClass: number | null;
  /** The highest class predicted at a compared station. */
  maxClass: number | null;
  /**
   * Compared stations by the predicted class minus the observed one. A
   * prediction below intensity 1 is class 0, so against an observed 1 it is
   * one class below.
   */
  differences: Record<ClassDifferencePart, number>;
  /** The capture of each observed intensity among the compared stations. */
  captures: Record<CapturePart, Capture>;
  /** Stations without a record that the method predicted at 1 or more. */
  unrecordedFelt: number;
  /**
   * The fraction, 0 to 1, of the stations the method predicted at 1 or more
   * that have no record, or null without such a station. It does not depend
   * on the compared stations.
   */
  falseAlarm: number | null;
}

/** The classes that each method predicted at the sites. */
export type Classes = ReadonlyMap<PredictedMethod, MethodClasses>;

/**
 * How each method compares with the observed classes on the same stations.
 * The sameClass and maxClass of each score are null without a compared
 * station.
 */
export interface Comparison {
  /**
   * Stations with an observed class and a class from every method given, or 0
   * without a method.
   */
  compared: number;
  /** The highest observed class of the quake, at any station. */
  observedMax: number | null;
  scores: ReadonlyMap<PredictedMethod, MethodScore>;
}

/** Counts of one method's classes, shown when there is nothing to compare. */
export interface ScenarioCount {
  /** Stations with a predicted class. */
  predicted: number;
  /** Stations predicted at intensity 1 or more (class 1 or more). */
  felt: number;
  /** Stations predicted at intensity 5+ or more (class 6 or more). */
  strong: number;
  /** The highest predicted class, or null without a predicted station. */
  maxClass: number | null;
}

const FELT_CLASS = 1;
const STRONG_CLASS = 6;

/** Returns the class of each site at which a method ran, by station number. */
function classesByStation(
  sites: SiteSet,
  classes: MethodClasses,
): Map<string, number> {
  const byStation = new Map<string, number>();
  sites.stations.forEach((station, index) => {
    if (
      classes.status[index] === STATUS_OK &&
      classes.intensityClass[index] >= 0
    ) {
      byStation.set(station.number, classes.intensityClass[index]);
    }
  });
  return byStation;
}

/** Returns the part of a predicted class minus the observed one. */
function differencePart(difference: number): ClassDifferencePart {
  if (difference <= -2) {
    return 'under2';
  }
  if (difference >= 2) {
    return 'over2';
  }
  return difference === -1 ? 'under1' : difference === 1 ? 'over1' : 'same';
}

/**
 * Scores predicted classes against observed ones, pair by pair, and rates the
 * false alarms among the felt predictions.
 */
function score(
  pairs: ReadonlyArray<[number, number]>,
  felt: FeltPredictions,
): MethodScore {
  const differences: Record<ClassDifferencePart, number> = {
    under2: 0,
    under1: 0,
    same: 0,
    over1: 0,
    over2: 0,
  };
  const captures: Record<CapturePart, Capture> = {
    capture1: {hits: 0, total: 0},
    capture4: {hits: 0, total: 0},
    capture5Lower: {hits: 0, total: 0},
    capture5Upper: {hits: 0, total: 0},
    capture6Lower: {hits: 0, total: 0},
  };
  let maxClass = 0;
  for (const [predicted, observed] of pairs) {
    differences[differencePart(predicted - observed)] += 1;
    for (const part of CAPTURE_PARTS) {
      const lowest = CAPTURE_CLASSES[part];
      if (observed >= lowest) {
        captures[part].total += 1;
        captures[part].hits += predicted >= lowest ? 1 : 0;
      }
    }
    maxClass = Math.max(maxClass, predicted);
  }
  const empty = pairs.length === 0;
  return {
    sameClass: empty ? null : differences.same / pairs.length,
    maxClass: empty ? null : maxClass,
    differences,
    captures,
    unrecordedFelt: felt.unrecorded,
    falseAlarm: felt.predicted === 0 ? null : felt.unrecorded / felt.predicted,
  };
}

/** The stations one method predicted at 1 or more. */
interface FeltPredictions {
  /** Stations with a class of 1 or more. */
  predicted: number;
  /** Of those, the stations without a record. */
  unrecorded: number;
}

/** Counts the stations with a class of 1 or more, and those without a record. */
function feltPredictions(
  classes: ReadonlyMap<string, number>,
  observations: ReadonlyMap<string, number>,
): FeltPredictions {
  const felt: FeltPredictions = {predicted: 0, unrecorded: 0};
  for (const [number, intensityClass] of classes) {
    if (intensityClass >= FELT_CLASS) {
      felt.predicted += 1;
      felt.unrecorded += observations.has(number) ? 0 : 1;
    }
  }
  return felt;
}

/** Returns the classes of each method by station number. */
function methodsByStation(
  sites: SiteSet,
  classes: Classes,
): Map<PredictedMethod, Map<string, number>> {
  return new Map(
    Array.from(classes, ([method, each]) => [
      method,
      classesByStation(sites, each),
    ]),
  );
}

/** Returns whether there is a method and each has a class at a station. */
function allClassify(
  byMethod: ReadonlyMap<PredictedMethod, ReadonlyMap<string, number>>,
  number: string,
): boolean {
  return (
    byMethod.size > 0 &&
    [...byMethod.values()].every(byStation => byStation.has(number))
  );
}

/**
 * Compares each method with the observed classes on the stations where every
 * one of them has a class, so that all methods are scored on the same
 * stations. Pass the equation whenever it was computed, whether or not it is
 * shown, so that showing it does not change the models' scores. Stations that
 * the database does not list are not compared, since they may have recorded
 * below intensity 1 or nothing.
 */
export function compareMethods(
  quake: Quake,
  sites: SiteSet,
  classes: Classes,
): Comparison {
  const byMethod = methodsByStation(sites, classes);
  let observedMax: number | null = null;
  for (const observed of quake.observations.values()) {
    observedMax = Math.max(observedMax ?? observed, observed);
  }
  const compared = [...quake.observations].filter(([number]) =>
    allClassify(byMethod, number),
  );
  return {
    compared: compared.length,
    observedMax,
    scores: new Map(
      Array.from(byMethod, ([method, byStation]) => {
        const pairs = compared.map(([number, observed]): [number, number] => [
          // Every method has a class at a compared station.
          byStation.get(number)!,
          observed,
        ]);
        const felt = feltPredictions(byStation, quake.observations);
        return [method, score(pairs, felt)];
      }),
    ),
  };
}

/** The counts of the breakdown, each of which can choose its stations. */
export const BREAKDOWN_PARTS = [
  ...CLASS_DIFFERENCE_PARTS,
  ...CAPTURE_PARTS,
  'felt',
  'unrecorded',
  'strong',
] as const;

/** One of the counts of the breakdown. */
export type BreakdownPart = (typeof BREAKDOWN_PARTS)[number];

/** A count of the breakdown that one method has. */
export interface BreakdownChoice {
  method: PredictedMethod;
  part: BreakdownPart;
}

/**
 * Returns the numbers of the stations that a count of the breakdown counts
 * for one method, none for a method without classes: the compared ones as
 * compareMethods takes them, and the predicted ones as scenarioCount and
 * feltPredictions do. A capture takes the compared stations that recorded its
 * intensity or more, its total, which are the same for every method.
 * @param classes The classes as for compareMethods, since they decide the
 *     compared stations.
 */
export function breakdownStations(
  quake: Quake,
  sites: SiteSet,
  classes: Classes,
  method: PredictedMethod,
  part: BreakdownPart,
): Set<string> {
  const byMethod = methodsByStation(sites, classes);
  const chosen = new Set<string>();
  for (const [number, intensityClass] of byMethod.get(method) ?? []) {
    const observed = quake.observations.get(number);
    const compared = observed !== undefined && allClassify(byMethod, number);
    const difference = compared
      ? differencePart(intensityClass - observed)
      : null;
    const recorded = (part: CapturePart) =>
      compared && observed >= CAPTURE_CLASSES[part];
    const inPart: Record<BreakdownPart, boolean> = {
      under2: difference === 'under2',
      under1: difference === 'under1',
      same: difference === 'same',
      over1: difference === 'over1',
      over2: difference === 'over2',
      capture1: recorded('capture1'),
      capture4: recorded('capture4'),
      capture5Lower: recorded('capture5Lower'),
      capture5Upper: recorded('capture5Upper'),
      capture6Lower: recorded('capture6Lower'),
      felt: intensityClass >= FELT_CLASS,
      unrecorded: intensityClass >= FELT_CLASS && observed === undefined,
      strong: intensityClass >= STRONG_CLASS,
    };
    if (inPart[part]) {
      chosen.add(number);
    }
  }
  return chosen;
}

/** Counts the predicted, felt and strong stations of one method's classes. */
export function scenarioCount(classes: MethodClasses): ScenarioCount {
  const count: ScenarioCount = {
    predicted: 0,
    felt: 0,
    strong: 0,
    maxClass: null,
  };
  classes.intensityClass.forEach((intensityClass, index) => {
    if (classes.status[index] !== STATUS_OK || intensityClass < 0) {
      return;
    }
    count.predicted += 1;
    count.felt += intensityClass >= FELT_CLASS ? 1 : 0;
    count.strong += intensityClass >= STRONG_CLASS ? 1 : 0;
    count.maxClass = Math.max(count.maxClass ?? intensityClass, intensityClass);
  });
  return count;
}
