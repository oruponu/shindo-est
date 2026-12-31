// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Predicts with the model at a set of sites.
 */

import {PredictionColumns} from './export';
import {Hypocenter} from './quake';
import {SiteSet} from './sites';
import {Model} from './wasm/shindo_est';

// The terms looked up so far. The model is a key too, since each model takes
// its own terms at the same sites.
const lookedUp = new WeakMap<Model, WeakMap<SiteSet, Float64Array>>();

/** The station terms a model takes at the sites, looked up once per site set. */
export function stationTerms(model: Model, sites: SiteSet): Float64Array {
  let bySites = lookedUp.get(model);
  if (bySites === undefined) {
    bySites = new WeakMap();
    lookedUp.set(model, bySites);
  }
  let terms = bySites.get(sites);
  if (terms === undefined) {
    terms = model.usesStationTerm
      ? Float64Array.from(sites.stations, station =>
          model.stationTerm(station.number),
        )
      : new Float64Array(sites.stations.length);
    bySites.set(sites, terms);
  }
  return terms;
}

/**
 * Predicts every column of the model at the sites for a hypocenter. Each site
 * takes the station term of its number, or 0 when the model does not have the
 * number or does not use the term.
 */
export function predictColumns(
  model: Model,
  hypocenter: Hypocenter,
  sites: SiteSet,
  offset: number,
): PredictionColumns {
  const prediction = model.predict(
    hypocenter.latitude,
    hypocenter.longitude,
    hypocenter.depth,
    hypocenter.magnitude,
    sites.latitude,
    sites.longitude,
    sites.arv,
    stationTerms(model, sites),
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
