// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Writes the predictions as CSV, for checking them against
 * another wrapper of the model.
 */

import {SiteSet} from './sites';

/** The columns of a prediction, one element per site. */
export interface PredictionColumns {
  /**
   * The status of each site: STATUS_OK (0), 1 for out of scope, and 2 for an
   * invalid input.
   */
  status: Int32Array;
  /** The JMA intensity class of each site, 0 to 9, or -1 without a value. */
  intensityClass: Int32Array;
  /** The instrumental intensity after the hurdle rule, with the offset. */
  instrumental: Float64Array;
  /** The probability that the site is felt, with the offset applied. */
  probability: Float64Array;
  /** The regressor's instrumental intensity before the offset. */
  regression: Float64Array;
}

const HEADER =
  'number,latitude,longitude,arv,status,intensity_class,instrumental,' +
  'probability,regression';

/**
 * Returns one line per site with its inputs and predictions. Numbers are
 * written as String() writes them, the shortest text that reads back as the
 * same number, and a missing value as NaN.
 */
export function predictionCsv(
  sites: SiteSet,
  prediction: PredictionColumns,
): string {
  const lines = [HEADER];
  sites.stations.forEach((station, index) => {
    const values = [
      sites.latitude[index],
      sites.longitude[index],
      sites.arv[index],
      prediction.status[index],
      prediction.intensityClass[index],
      prediction.instrumental[index],
      prediction.probability[index],
      prediction.regression[index],
    ];
    lines.push(
      [station.number, ...values.map(value => String(value))].join(','),
    );
  });
  return lines.join('\n') + '\n';
}
