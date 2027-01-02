// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Writes the predictions as CSV, for comparing them with those
 * of another wrapper of the models.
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

/** A model's identifiers, and its station terms and predictions at the sites. */
export interface ModelPrediction {
  /** The id of a served model in the data index, or 'local'. */
  id: string;
  /** The model_id of the manifest. */
  modelId: string;
  /** The station term of each site, as given to the model. */
  stationTerm: Float64Array;
  columns: PredictionColumns;
}

const HEADER =
  'model,model_id,number,latitude,longitude,arv,station_term,status,' +
  'intensity_class,instrumental,probability,regression';

/**
 * Returns the text as a CSV field, quoted only if it holds a comma, a double
 * quote, or a line break.
 */
function textField(text: string): string {
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

/**
 * Returns the text, with an apostrophe in front if a spreadsheet could take it
 * for a formula. NFKC turns full-width signs into ASCII ones, so they count too.
 */
function withoutFormula(text: string): string {
  return /^\s*[=+\-@]/.test(text.normalize('NFKC')) ? `'${text}` : text;
}

/**
 * Returns one record per model and site with the inputs and predictions, model
 * by model. Numbers are written as String() writes them, so that they read back
 * as the same numbers. A missing value is written as NaN, except for a missing
 * intensity class, which is written as -1.
 */
export function predictionCsv(
  sites: SiteSet,
  predictions: readonly ModelPrediction[],
): string {
  const lines = [HEADER];
  for (const {id, modelId, stationTerm, columns} of predictions) {
    // The model_id of a file that the user loads may look like a formula.
    const safeModelId = withoutFormula(modelId);
    sites.stations.forEach((station, index) => {
      const texts = [id, safeModelId, station.number];
      const numbers = [
        sites.latitude[index],
        sites.longitude[index],
        sites.arv[index],
        stationTerm[index],
        columns.status[index],
        columns.intensityClass[index],
        columns.instrumental[index],
        columns.probability[index],
        columns.regression[index],
      ];
      lines.push(
        [
          ...texts.map(text => textField(text)),
          ...numbers.map(value => String(value)),
        ].join(','),
      );
    });
  }
  return lines.join('\n') + '\n';
}
