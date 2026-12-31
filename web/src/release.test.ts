// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Checks that each released model predicts what was recorded for
 * the quakes served with the page, so that a change to the library that
 * should not change a prediction is caught. Each model and station term input
 * has its own suite, so that they can be run separately.
 */

import {createHash} from 'node:crypto';
import {existsSync, readFileSync, writeFileSync} from 'node:fs';
import {beforeAll, describe, expect, it} from 'vitest';

import {parseDataIndex} from './hosted';
import {Quake, parseQuake} from './quake';
import {SiteSet, quakeSites, uniformArv} from './sites';
import {Station, parseStationList} from './stations';
import {Model, initSync} from './wasm/shindo_est';

const DATA = new URL('../public/data/', import.meta.url);
const DIGESTS = new URL('../fixtures/release-digests.json', import.meta.url);
const TIMEOUT_MS = 120_000;
const JSON_INDENT = 2;
// Without the data a local run skips the check; CI and a run that writes the
// digests must not.
const WRITING = process.env.SHINDO_EST_WRITE_DIGESTS === '1';
const REQUIRED = process.env.CI !== undefined || WRITING;
const INDEX = new URL('index.json', DATA);
const RELEASE = new URL('../release.json', import.meta.url);
const HAS_DATA = existsSync(INDEX);
// A model that takes no station term must predict the same whatever it is
// given.
const UNUSED_STATION_TERMS = [0, 0.7];

interface QuakeDigest {
  siteCount: number;
  /** The SHA-256 of the result arrays, as hexadecimal. */
  sha256: string;
}

interface ModelDigest {
  /** The SHA-256 of the model file, as hexadecimal. */
  model: string;
  /** What is recorded for each quake, by quake ID. */
  quakes: Record<string, QuakeDigest>;
}

/** The contents of release-digests.json. */
interface Digests {
  /** What is recorded for each model, by model ID. */
  models: Record<string, ModelDigest>;
}

/** The station terms that a model is checked with. */
interface StationTermInput {
  /** What the name of the suite says of the terms. */
  label: string;
  termOf(station: Station): number;
}

interface QuakeSites {
  quake: Quake;
  sites: SiteSet;
}

/** A model and the station terms it is checked with. */
interface Case {
  id: string;
  model: Model;
  /** The SHA-256 of the model file, as hexadecimal. */
  modelDigest: string;
  input: StationTermInput;
  /** Whether the predictions of this case are recorded for its model. */
  records: boolean;
  quakes: QuakeSites[];
}

/** Returns the SHA-256 of the chunks joined, as hexadecimal. */
function sha256(...chunks: Uint8Array[]): string {
  const hash = createHash('sha256');
  for (const chunk of chunks) {
    hash.update(chunk);
  }
  return hash.digest('hex');
}

/** Returns the bytes of an array, without copying them. */
function bytesOf(array: Int32Array | Float64Array): Uint8Array {
  return new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
}

function readDigests(): Digests {
  // Only recordDigest writes the file, so its contents are Digests.
  return existsSync(DIGESTS)
    ? (JSON.parse(readFileSync(DIGESTS, 'utf8')) as Digests)
    : {models: {}};
}

/**
 * Records a model that has no record of its file. A record of the same file is
 * kept, so that a change to the library cannot replace it.
 */
function recordDigest(id: string, digest: ModelDigest): void {
  const digests = readDigests();
  if (digests.models[id]?.model === digest.model) {
    return;
  }
  digests.models[id] = digest;
  writeFileSync(DIGESTS, JSON.stringify(digests, null, JSON_INDENT) + '\n');
}

/** Returns the SHA-256 of each released data file, by file name. */
function releasedFiles(): Record<string, string> {
  // scripts/fetch-release.js checks the file before it fetches the data.
  const release = JSON.parse(readFileSync(RELEASE, 'utf8')) as {
    files: Record<string, string>;
  };
  return release.files;
}

/** Throws an Error if a data file is missing or is not the released one. */
function checkData(files: Record<string, string>): void {
  for (const [name, digest] of Object.entries(files)) {
    const file = new URL(name, DATA);
    if (!existsSync(file) || sha256(readFileSync(file)) !== digest) {
      throw new Error(
        `web/public/data/${name} is missing or is not the released file: ` +
          'run npm run fetch-release',
      );
    }
  }
}

/**
 * Predicts a quake at its sites, with a station term for each, and returns
 * what is recorded for it.
 */
function digestQuake(
  model: Model,
  {quake, sites}: QuakeSites,
  stationTerm: Float64Array,
): QuakeDigest {
  const hypocenter = quake.hypocenter;
  const prediction = model.predict(
    hypocenter.latitude,
    hypocenter.longitude,
    hypocenter.depth,
    hypocenter.magnitude,
    sites.latitude,
    sites.longitude,
    sites.arv,
    stationTerm,
    /* offset= */ 0,
  );
  try {
    // Status 0 everywhere means no NaN, whose bit pattern can vary, so the
    // digest depends only on the values.
    expect(
      prediction.status.some(status => status !== 0),
      `quake ${quake.id} has a site without a prediction`,
    ).toBe(false);
    return {
      siteCount: sites.stations.length,
      sha256: sha256(
        bytesOf(prediction.status),
        bytesOf(prediction.intensityClass),
        bytesOf(prediction.instrumental),
        bytesOf(prediction.probability),
        bytesOf(prediction.regression),
      ),
    };
  } finally {
    prediction.free();
  }
}

function stationTermInputs(model: Model): StationTermInput[] {
  if (model.usesStationTerm) {
    return [
      {
        label: 'the station term of each site',
        termOf: station => model.stationTerm(station.number),
      },
    ];
  }
  return UNUSED_STATION_TERMS.map(term => ({
    label: `a station term of ${term} at every site`,
    termOf: () => term,
  }));
}

/**
 * Opens the released data and models, and returns the cases to check. This is
 * done before the suites are declared, since the station terms to check a
 * model with depend on it.
 * @throws {Error} A data file is missing or is not the released one, or
 *     release.json does not list a model file.
 */
function releasedCases(): Case[] {
  initSync({
    module: readFileSync(new URL('./wasm/shindo_est_bg.wasm', import.meta.url)),
  });
  const files = releasedFiles();
  checkData(files);
  const index = parseDataIndex(readFileSync(INDEX, 'utf8'));
  const stations = parseStationList(
    readFileSync(new URL(index.stations, DATA), 'utf8'),
  );
  const arv = uniformArv(stations);
  const quakes = index.quakes.map((name): QuakeSites => {
    const quake = parseQuake(readFileSync(new URL(name, DATA), 'utf8'));
    return {quake, sites: quakeSites(stations, arv, quake)};
  });
  return index.models.flatMap(({id, file}) => {
    if (!(file in files)) {
      throw new Error(`release.json does not list the model file ${file}`);
    }
    const model = Model.fromBytes(readFileSync(new URL(file, DATA)));
    return stationTermInputs(model).map((input, position) => ({
      id,
      model,
      modelDigest: files[file],
      input,
      records: position === 0,
      quakes,
    }));
  });
}

const cases = HAS_DATA || REQUIRED ? releasedCases() : [];

if (cases.length === 0) {
  it.skip('predicts as recorded: the released data is missing', () => {});
}

for (const {id, model, modelDigest, input, records, quakes} of cases) {
  describe(`the released model ${id} with ${input.label}`, () => {
    const computed: Record<string, QuakeDigest> = {};
    // The IDs of the quakes whose station terms are all 0.
    const withoutTerm: string[] = [];

    beforeAll(() => {
      for (const entry of quakes) {
        const terms = Float64Array.from(entry.sites.stations, station =>
          input.termOf(station),
        );
        if (terms.every(term => term === 0)) {
          withoutTerm.push(entry.quake.id);
        }
        computed[entry.quake.id] = digestQuake(model, entry, terms);
      }
      if (WRITING && records) {
        recordDigest(id, {model: modelDigest, quakes: computed});
      }
      if (readDigests().models[id]?.model !== modelDigest) {
        throw new Error(
          `release-digests.json has no record of the model ${id}: record ` +
            'it as web/fixtures/README.md describes',
        );
      }
    }, TIMEOUT_MS);

    it('predicts as recorded', () => {
      const recorded = readDigests().models[id].quakes;
      expect(Object.keys(computed).sort()).toEqual(
        Object.keys(recorded).sort(),
      );
      const differing = Object.keys(recorded).filter(
        quake =>
          computed[quake].siteCount !== recorded[quake].siteCount ||
          computed[quake].sha256 !== recorded[quake].sha256,
      );
      expect(differing, 'quakes whose predictions differ').toEqual([]);
    });

    if (model.usesStationTerm) {
      it('has a station term in every quake', () => {
        expect(withoutTerm, 'quakes without a station term').toEqual([]);
      });
    }
  });
}
