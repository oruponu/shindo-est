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
