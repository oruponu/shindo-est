// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Writes the lines that report a prediction and its comparison
 * with the observation.
 */

import {Summary} from './compare';
import {STATUS_INVALID_INPUT, STATUS_OUT_OF_SCOPE} from './intensity';
import {SiteSet} from './sites';

/**
 * Returns the line that reports a prediction: the sites, the time, the
 * stations left out, and the sites that got no intensity.
 * @param status The status of each site, as the WebAssembly API gives.
 * @param elapsed The time of the prediction in milliseconds.
 */
export function predictionText(
  sites: SiteSet,
  status: Int32Array,
  elapsed: number,
): string {
  let text = `${quantity(sites.stations.length, 'site')}, ${elapsed.toFixed(1)} ms`;
  const leftOut: string[] = [];
  if (sites.withoutArv > 0) {
    leftOut.push(`${quantity(sites.withoutArv, 'station')} without an ARV`);
  }
  if (sites.withoutPosition > 0) {
    const stations =
      leftOut.length === 0
        ? quantity(sites.withoutPosition, 'station')
        : count(sites.withoutPosition);
    leftOut.push(`${stations} not in the station list`);
  }
  if (leftOut.length > 0) {
    text += ` (${leftOut.join(' and ')} left out)`;
  }
  const outOfScope = status.filter(value => value === STATUS_OUT_OF_SCOPE);
  if (outOfScope.length > 0) {
    // The page passes only finite hypocenter values, so the one reason left
    // for the core to put a call out of scope is the magnitude.
    text +=
      `; out of scope at ${quantity(outOfScope.length, 'site')}, as the ` +
      'model needs a magnitude above 0';
  }
  const invalid = status.filter(value => value === STATUS_INVALID_INPUT);
  if (invalid.length > 0) {
    text += `; invalid input at ${quantity(invalid.length, 'site')}`;
  }
  return text;
}

/**
 * Returns the lines of the summary.
 * @param usesArv Whether the model takes the ARV, so that a missing ARV is a
 *     reason a station has no prediction.
 */
export function summaryLines(summary: Summary, usesArv: boolean): string[] {
  const reasons = usesArv
    ? 'not in the station list, no ARV, or no result'
    : 'not in the station list or no result';
  const compared =
    summary.compared === 0
      ? 'Compared 0 stations.'
      : `Compared ${quantity(summary.compared, 'station')}: same class ` +
        `${percent(summary.sameClass / summary.compared)}, within one ` +
        `class ${percent(summary.withinOne / summary.compared)}.`;
  return [
    compared,
    `Predicted below intensity 1 among them: ${count(summary.predictedBelowOne)}`,
    `Observed without a prediction (${reasons}): ` +
      count(summary.observedWithoutPrediction),
    `Sites not listed in the database: ${count(summary.notListed)} ` +
      `(predicted at intensity 1 or more: ${count(summary.notListedPredictedFelt)})`,
    `Observations at stations not in operation: ${count(summary.unmatched)}`,
    `Observations of an unknown class: ${count(summary.unknownClasses)}`,
  ];
}

/** Returns a whole number with thousands separators. */
export function count(value: number): string {
  return value.toLocaleString('en-US');
}

/** Returns a count with a noun, adding "s" unless the count is one. */
export function quantity(value: number, noun: string): string {
  return `${count(value)} ${value === 1 ? noun : `${noun}s`}`;
}

/** Returns a fraction as a percentage with one decimal place. */
export function percent(fraction: number): string {
  return `${(fraction * 100).toFixed(1)}%`;
}
