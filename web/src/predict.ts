// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Predicts with the model at a set of sites.
 */

import {PredictionColumns} from './export';
import {Hypocenter} from './quake';
import {SiteSet} from './sites';
import {Model} from './wasm/shindo_est';

/**
 * Predicts every column of the model at the sites for a hypocenter. Each site
 * takes the station term of its number from the model, which is 0 for a
 * number the model does not have.
 */
export function predictColumns(
  model: Model,
  hypocenter: Hypocenter,
  sites: SiteSet,
  offset: number,
): PredictionColumns {
  const stationTerm = Float64Array.from(sites.stations, station =>
    model.stationTerm(station.number),
  );
  const prediction = model.predict(
    hypocenter.latitude,
    hypocenter.longitude,
    hypocenter.depth,
    hypocenter.magnitude,
    sites.latitude,
    sites.longitude,
    sites.arv,
    stationTerm,
    offset,
  );
  try {
    return {
      status: prediction.status,
      intensityClass: prediction.intensityClass,
      instrumental: prediction.instrumental,
      probability: prediction.probability,
      regression: prediction.regression,
    };
  } finally {
    prediction.free();
  }
}
