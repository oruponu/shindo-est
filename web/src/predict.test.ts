// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {readFileSync} from 'node:fs';
import {beforeAll, describe, expect, it, vi} from 'vitest';

import {PredictionColumns} from './export';
import {modelUsesArv} from './manifest';
import {predictColumns} from './predict';
import {Hypocenter} from './quake';
import {PageData, joinLoaded, siteArv} from './settings';
import {SiteSet, scenarioSites} from './sites';
import {Station} from './stations';
import {Model, initSync} from './wasm/shindo_est';

const FIXTURES = new URL('../../tests/fixtures/', import.meta.url);
const HYPOCENTER: Hypocenter = {
  latitude: 35.02,
  longitude: 140.02,
  depth: 80,
  magnitude: 6.5,
};
const OFFSET = 0.1;
const COLUMNS = [
  'status',
  'intensityClass',
  'instrumental',
  'probability',
  'regression',
] as const;

function station(number: string, latitude: number, longitude: number): Station {
  return {number, name: number, latitude, longitude, inOperation: true};
}

// The table of the station term fixture has the first two numbers, with 0.4
// and -0.3, and not the third.
const STATIONS = [
  station('9990001', 35.02, 140.02),
  station('9990002', 35.02, 140.17),
  station('1234567', 35.1, 140.1),
];
const SITES = sitesOf(STATIONS);

/** Returns the stations as sites with an ARV of 1. */
function sitesOf(stations: Station[]): SiteSet {
  return {
    stations,
    latitude: Float64Array.from(stations, site => site.latitude),
    longitude: Float64Array.from(stations, site => site.longitude),
    arv: Float64Array.from(stations, () => 1),
    withoutArv: 0,
    withoutPosition: 0,
  };
}

function openModel(bundle: string): Model {
  return Model.fromBytes(
    readFileSync(new URL(`${bundle}/model.bin`, FIXTURES)),
  );
}

/** Predicts at the sites with the station terms given. */
function predictWith(model: Model, stationTerm: number[]): PredictionColumns {
  const prediction = model.predict(
    HYPOCENTER.latitude,
    HYPOCENTER.longitude,
    HYPOCENTER.depth,
    HYPOCENTER.magnitude,
    SITES.latitude,
    SITES.longitude,
    SITES.arv,
    Float64Array.from(stationTerm),
    OFFSET,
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

/** Returns the columns as plain arrays, which toEqual compares by Object.is. */
function plain(columns: PredictionColumns): Record<string, number[]> {
  return Object.fromEntries(
    COLUMNS.map(name => [name, Array.from(columns[name])]),
  );
}

/**
 * Predicts with predictColumns, and returns its columns and the station terms
 * it gave the model.
 */
function predictAndCapture(
  model: Model,
  sites: SiteSet,
): {columns: Record<string, number[]>; stationTerm: number[]} {
  const predict = vi.spyOn(model, 'predict');
  try {
    const columns = plain(predictColumns(model, HYPOCENTER, sites, OFFSET));
    expect(predict).toHaveBeenCalledOnce();
    return {columns, stationTerm: Array.from(predict.mock.calls[0][7])};
  } finally {
    predict.mockRestore();
  }
}

describe('predictColumns', () => {
  beforeAll(() => {
    initSync({
      module: readFileSync(
        new URL('./wasm/shindo_est_bg.wasm', import.meta.url),
      ),
    });
  });

  it('gives each site the station term of its number', () => {
    const model = openModel('station-term-bundle');
    try {
      const {columns, stationTerm} = predictAndCapture(model, SITES);
      expect(stationTerm).toEqual([0.4, -0.3, 0]);
      expect(columns.status).toEqual([0, 0, 0]);
      expect(columns).toEqual(plain(predictWith(model, [0.4, -0.3, 0])));
      expect(columns).not.toEqual(plain(predictWith(model, [0, 0, 0])));
    } finally {
      model.free();
    }
  });

  it('keeps the station terms in the order of the sites', () => {
    const model = openModel('station-term-bundle');
    try {
      const sites = sitesOf([...STATIONS].reverse());
      expect(predictAndCapture(model, sites).stationTerm).toEqual([
        0, -0.3, 0.4,
      ]);
    } finally {
      model.free();
    }
  });

  // The fixture's arv_source starts with none, which alone keeps a model
  // from asking for an ARV table, so the second case gives it an ARV source.
  it.each([
    ['as its manifest says', (manifest: string) => manifest],
    [
      'with an ARV source in its manifest',
      (manifest: string) =>
        manifest.replace(/^arv_source=.*$/m, 'arv_source=Cabinet Office ...'),
    ],
  ])(
    'uses the terms of a station term model read from a file, %s',
    (_, manifestOf) => {
      // As the page joins a model file read by the user, without an ARV table.
      const served = openModel('bundle');
      const model = openModel('station-term-bundle');
      try {
        const data: PageData<Model> = {
          model: served,
          usesArv: false,
          arvTable: null,
          stations: STATIONS,
          stationListDate: null,
          quakes: [],
        };
        const joined = joinLoaded(data, null, {
          field: 'model',
          model,
          usesArv: modelUsesArv({
            manifest: manifestOf(model.manifest),
            usesStationTerm: model.usesStationTerm,
          }),
        });
        expect(joined.waiting).toBeNull();
        expect(joined.data.model).toBe(model);
        const sites = scenarioSites(joined.data.stations, siteArv(joined.data));
        const {columns, stationTerm} = predictAndCapture(
          joined.data.model,
          sites,
        );
        expect(stationTerm).toEqual([0.4, -0.3, 0]);
        expect(columns).toEqual(plain(predictWith(model, [0.4, -0.3, 0])));
      } finally {
        model.free();
        served.free();
      }
    },
  );

  it('asks a model without the station term for none', () => {
    const model = openModel('bundle');
    const lookUp = vi.spyOn(model, 'stationTerm');
    try {
      const {stationTerm} = predictAndCapture(model, sitesOf(STATIONS));
      expect(stationTerm).toEqual([0, 0, 0]);
      expect(lookUp).not.toHaveBeenCalled();
    } finally {
      model.free();
    }
  });

  it('looks the station terms up once for each set of sites', () => {
    const model = openModel('station-term-bundle');
    const lookUp = vi.spyOn(model, 'stationTerm');
    try {
      const sites = sitesOf(STATIONS);
      predictAndCapture(model, sites);
      expect(predictAndCapture(model, sites).stationTerm).toEqual([
        0.4, -0.3, 0,
      ]);
      expect(lookUp).toHaveBeenCalledTimes(STATIONS.length);
      const others = sitesOf([...STATIONS].reverse());
      expect(predictAndCapture(model, others).stationTerm).toEqual([
        0, -0.3, 0.4,
      ]);
      expect(lookUp).toHaveBeenCalledTimes(2 * STATIONS.length);
    } finally {
      model.free();
    }
  });

  it('looks them up apart for each model at the same sites', () => {
    const first = openModel('bundle');
    const second = openModel('station-term-bundle');
    try {
      const sites = sitesOf(STATIONS);
      expect(predictAndCapture(first, sites).stationTerm).toEqual([0, 0, 0]);
      expect(predictAndCapture(second, sites).stationTerm).toEqual([
        0.4, -0.3, 0,
      ]);
    } finally {
      first.free();
      second.free();
    }
  });

  it('gives a station term of 0 to a model that takes the ARV', () => {
    const model = openModel('bundle');
    try {
      const {columns, stationTerm} = predictAndCapture(model, SITES);
      expect(stationTerm).toEqual([0, 0, 0]);
      expect(columns.status).toEqual([0, 0, 0]);
      expect(columns).toEqual(plain(predictWith(model, [0, 0, 0])));
    } finally {
      model.free();
    }
  });
});
