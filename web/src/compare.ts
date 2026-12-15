// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Compares the predicted classes with those observed in a
 * quake.
 */

import {STATUS_OK} from './intensity';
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

/** How one method's classes compare with the observed ones. */
export interface MethodScore {
  /** The fraction, 0 to 1, of compared stations in the observed class. */
  sameClass: number | null;
  /** The fraction of compared stations within one class of the observed. */
  withinOne: number | null;
  /** The highest class predicted at a compared station. */
  maxClass: number | null;
  /** Compared stations in the observed class. */
  sameCount: number;
  /** Compared stations within one class of the observed, the same included. */
  withinOneCount: number;
  /**
   * Compared stations predicted below intensity 1. Each recorded intensity 1
   * or more, as the database lists no other.
   */
  belowOne: number;
  /** Stations without a record that the method predicted at 1 or more. */
  unrecordedFelt: number;
}

/**
 * How the model, and the equation when it ran, compare with the observed
 * classes on the same stations. The fractions and maxClass of each score are
 * null without a compared station.
 */
export interface Comparison {
  /** Stations with an observed class and a class from every method given. */
  compared: number;
  /** The highest observed class of the quake, at any station. */
  observedMax: number | null;
  model: MethodScore;
  /** The equation's score, or null when it was not given. */
  equation: MethodScore | null;
  /** Chosen stations that the database does not list. */
  notListed: number;
  /** Stations with an observed class but no model prediction. */
  observedWithoutPrediction: number;
  /** Observations at stations not in operation in the station list. */
  unmatched: number;
  /** Observations whose class was not known. */
  unknownClasses: number;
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

/** Scores predicted classes against observed ones, pair by pair. */
function score(
  pairs: ReadonlyArray<[number, number]>,
  unrecordedFelt: number,
): MethodScore {
  let same = 0;
  let within = 0;
  let belowOne = 0;
  let maxClass = 0;
  for (const [predicted, observed] of pairs) {
    const difference = Math.abs(predicted - observed);
    same += difference === 0 ? 1 : 0;
    within += difference <= 1 ? 1 : 0;
    belowOne += predicted < FELT_CLASS ? 1 : 0;
    maxClass = Math.max(maxClass, predicted);
  }
  const empty = pairs.length === 0;
  return {
    sameClass: empty ? null : same / pairs.length,
    withinOne: empty ? null : within / pairs.length,
    maxClass: empty ? null : maxClass,
    sameCount: same,
    withinOneCount: within,
    belowOne,
    unrecordedFelt,
  };
}

/** Counts the stations without a record that have a class of 1 or more. */
function unrecordedFelt(
  classes: ReadonlyMap<string, number>,
  observations: ReadonlyMap<string, number>,
): number {
  let count = 0;
  for (const [number, intensityClass] of classes) {
    count += intensityClass >= FELT_CLASS && !observations.has(number) ? 1 : 0;
  }
  return count;
}

/**
 * Compares the model, and the equation, with the observed classes on the
 * stations where every one of them has a class, so that both methods are
 * scored on the same stations. Pass the equation whenever it was computed,
 * whether or not it is shown, so that showing it does not change the model's
 * score; pass null only when it was not computed. Stations that the database
 * does not list are not compared, since they may have recorded below
 * intensity 1 or nothing.
 */
export function compareMethods(
  quake: Quake,
  sites: SiteSet,
  model: MethodClasses,
  equation: MethodClasses | null,
): Comparison {
  const modelClasses = classesByStation(sites, model);
  const equationClasses =
    equation === null ? null : classesByStation(sites, equation);
  const modelPairs: Array<[number, number]> = [];
  const equationPairs: Array<[number, number]> = [];
  let observedMax: number | null = null;
  let observedWithoutPrediction = 0;
  for (const [number, observed] of quake.observations) {
    observedMax = Math.max(observedMax ?? observed, observed);
    const modelClass = modelClasses.get(number);
    if (modelClass === undefined) {
      observedWithoutPrediction += 1;
      continue;
    }
    const equationClass = equationClasses?.get(number);
    if (equationClasses !== null && equationClass === undefined) {
      continue;
    }
    modelPairs.push([modelClass, observed]);
    if (equationClass !== undefined) {
      equationPairs.push([equationClass, observed]);
    }
  }
  const notListed = sites.stations.filter(
    station => !quake.observations.has(station.number),
  ).length;
  return {
    compared: modelPairs.length,
    observedMax,
    model: score(modelPairs, unrecordedFelt(modelClasses, quake.observations)),
    equation:
      equationClasses === null
        ? null
        : score(
            equationPairs,
            unrecordedFelt(equationClasses, quake.observations),
          ),
    notListed,
    observedWithoutPrediction,
    unmatched: quake.unmatchedStations,
    unknownClasses: quake.unknownClasses,
  };
}

/** The counts of the breakdown, each of which can choose its stations. */
export const BREAKDOWN_PARTS = [
  'same',
  'withinOne',
  'belowOne',
  'felt',
  'unrecorded',
  'strong',
] as const;

/** One of the counts of the breakdown. */
export type BreakdownPart = (typeof BREAKDOWN_PARTS)[number];

/** A count of the breakdown that one method has. */
export interface BreakdownChoice {
  method: 'model' | 'equation';
  part: BreakdownPart;
}

/**
 * Returns the numbers of the stations that a count of the breakdown counts
 * for one method: the compared ones as compareMethods takes them, and the
 * predicted ones as scenarioCount and unrecordedFelt do.
 * @param equation The equation's classes whenever they were computed, as for
 *     compareMethods, since they decide the compared stations.
 */
export function breakdownStations(
  quake: Quake,
  sites: SiteSet,
  model: MethodClasses,
  equation: MethodClasses | null,
  method: 'model' | 'equation',
  part: BreakdownPart,
): Set<string> {
  const modelClasses = classesByStation(sites, model);
  const equationClasses =
    equation === null ? null : classesByStation(sites, equation);
  const chosen = new Set<string>();
  const classes = method === 'model' ? modelClasses : equationClasses;
  if (classes === null) {
    return chosen;
  }
  for (const [number, intensityClass] of classes) {
    const observed = quake.observations.get(number);
    const compared =
      observed !== undefined &&
      modelClasses.has(number) &&
      (equationClasses?.has(number) ?? true);
    const difference = compared ? Math.abs(intensityClass - observed) : null;
    const inPart: Record<BreakdownPart, boolean> = {
      same: difference === 0,
      withinOne: difference !== null && difference <= 1,
      belowOne: compared && intensityClass < FELT_CLASS,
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
